"""Durable, stage-barrier scheduling for paired fake-quantization experiments."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Queue
from typing import Any

from .config_io import read_config, write_json
from .fake_quant_validation import ABLATION_METHODS, sha256, wait_for_gpu


def stage_methods(config, stage):
    methods = stage.get("methods", config.get("methods", []))
    if (
        not methods or methods[0] != "fp" or "baseline" not in methods
        or len(set(methods)) != len(methods) or not set(methods) <= set(ABLATION_METHODS)
    ):
        raise ValueError("Each stage needs FP first, a reconstruction baseline, and unique supported methods")
    return methods


def build_runs(config: dict[str, Any], root: Path) -> dict[str, dict[int, dict[str, Any]]]:
    seeds = config["seeds"]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("A multi-seed campaign needs at least two distinct seeds")
    names = [stage["name"] for stage in config["stages"]]
    if len(set(names)) != len(names) or any(not name.replace("-", "").isalnum() for name in names):
        raise ValueError("Stage names must be distinct alphanumeric slugs")
    runs = {}
    for stage in config["stages"]:
        stage_methods(config, stage)
        runs[stage["name"]] = {}
        for seed in seeds:
            run = {**config["base"], **stage.get("overrides", {}), "seed": seed}
            run["output_dir"] = str(root / stage["name"] / f"seed-{seed}")
            if config.get("shared_native_bf16"):
                run["campaign_managed"] = True
                run["native_bf16_cache"] = str(root / "native-bf16")
            if "eval_seed" not in run:
                raise ValueError("Use one explicit fixed eval_seed for paired seed comparisons")
            runs[stage["name"]][seed] = run
    return runs


def aggregate_stage(root: Path, seeds: list[int], methods: list[str], *, native_bf16=None) -> dict[str, Any]:
    rows = {}
    eval_hashes = set()
    for seed in seeds:
        for method in methods:
            directory = root / f"seed-{seed}" / method
            if not (directory / "metrics.json").exists():
                continue
            row = json.loads((directory / "metrics.json").read_text())
            manifest = json.loads((directory / "manifest.json").read_text())
            eval_hashes.add(manifest["test_tokens_sha256"])
            rows[seed, method] = {
                "perplexity": row.get("wikitext", row)["perplexity"],
                "nll": row.get("wikitext", row)["nll"],
                "selected_blocks_jaccard": row["selected_blocks_jaccard"],
                "overall_jaccard": row["routing"]["overall_jaccard"],
                **(native_bf16 if method == "fp" and native_bf16 else row.get("downstream", {})).get("scores", {}),
            }
    if len(eval_hashes) > 1:
        raise ValueError("Cannot pair runs evaluated on different token windows")
    result = {"complete": len(rows) == len(seeds) * len(methods), "methods": {}}
    for method in methods:
        available = [seed for seed in seeds if (seed, method) in rows]
        if not available:
            continue
        summary = {"seeds": available, "per_seed": {str(seed): rows[seed, method] for seed in available}}
        for metric in rows[available[0], method]:
            values = [rows[seed, method][metric] for seed in available]
            paired = [
                rows[seed, method][metric] - rows[seed, "baseline"][metric]
                for seed in available if metric in rows.get((seed, "baseline"), {})
            ]
            summary[metric] = {
                "mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else None,
                "paired_seeds": [seed for seed in available if metric in rows.get((seed, "baseline"), {})],
                "paired_delta_mean": statistics.mean(paired) if paired else None,
                "paired_delta_std": statistics.stdev(paired) if len(paired) > 1 else None,
            }
        result["methods"][method] = summary
    return result


def verify_completed(directory: Path, config: dict[str, Any]) -> bool:
    if not (directory / "metrics.json").exists():
        return False
    manifest = json.loads((directory / "manifest.json").read_text())
    metrics = json.loads((directory / "metrics.json").read_text())
    if manifest["config"] != config or metrics["fingerprint"] != manifest["fingerprint"]:
        raise ValueError(f"Completed result is incompatible with this campaign: {directory}")
    for name, expected in manifest["source_hashes"].items():
        if sha256(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"Source changed since completed run: {name}; use a new campaign output directory")
    if directory.name == "fp" and not (directory / "reference.pt").exists():
        raise FileNotFoundError(f"Missing completed FP reference: {directory}")
    return True


def execute_stage(stage: str, seeds: list[int], worker, *, cards=None, executor_factory=ThreadPoolExecutor) -> None:
    def work_card(card, assigned):
        for seed in assigned:
            worker(stage, seed, card)

    with executor_factory(max_workers=len(cards) if cards else len(seeds)) as executor:
        futures = (
            [executor.submit(work_card, card, seeds[index::len(cards)]) for index, card in enumerate(cards)]
            if cards else [executor.submit(worker, stage, seed) for seed in seeds]
        )
        for future in futures:
            future.result()


def run_campaign(config_path: Path, visible_gpus: list[str]) -> None:
    config = read_config(config_path)
    root = Path(config["output_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    runs = build_runs(config, root)
    if not visible_gpus or (config.get("shared_native_bf16") and len(visible_gpus) < 2):
        raise ValueError("Provide idle GPUs, including a separate native BF16 GPU for a shared reference")
    with (root / "controller.lock").open("w") as controller_lock:
        fcntl.flock(controller_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if "reasoning_data_dir" in config["base"]:
            from .reasoning_data import load_prepared

            try:
                for seed in config["seeds"]:
                    base = config["base"]
                    load_prepared({**base, "seed": seed}, Path(base["model"]) / "tokenizer.json")
            except (FileNotFoundError, ValueError) as exc:
                write_json(root / "status.json", {"phase": "blocked", "error": str(exc), "updated_at": time.time()})
                raise
        _run_locked(config, root, runs, visible_gpus)


def _run_locked(config, root: Path, runs, visible_gpus: list[str]) -> None:
    gpu_info = [wait_for_gpu(gpu) for gpu in visible_gpus]
    if "physical_gpus" in config and sorted(gpu["physical_index"] for gpu in gpu_info) != sorted(config["physical_gpus"]):
        raise ValueError(f"This campaign requires exactly physical GPUs {config['physical_gpus']}")
    if len({gpu["uuid"] for gpu in gpu_info}) != len(gpu_info):
        raise ValueError("GPU assignments must be distinct")
    with ExitStack() as gpu_locks:
        for gpu in gpu_info:
            lock = gpu_locks.enter_context(Path(f"/tmp/vsraq-{gpu['uuid']}.lock").open("w"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = root / "campaign.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text())["config"] != config:
            raise ValueError("Campaign configuration changed; choose a new output directory")
        write_json(manifest_path, {"config": config, "gpus": gpu_info})
        for stage, seeds in runs.items():
            for seed, run in seeds.items():
                write_json(root / stage / f"seed-{seed}" / "config.json", run)
        stage_matrix = {stage["name"]: stage_methods(config, stage) for stage in config["stages"]}
        status = {"phase": "running", "pid": os.getpid(), "jobs": {}, "updated_at": time.time()}
        status_lock = threading.Lock()

        def update(job: str, **values) -> None:
            with status_lock:
                status["jobs"].setdefault(job, {}).update(values)
                if values.get("phase") == "failed":
                    status.update(phase="failed", error=f"{job} failed; inspect its log")
                status["updated_at"] = time.time()
                write_json(root / "status.json", status)

        def worker(stage, seed, gpu, method, *, benchmark=False):
            run = runs[stage][seed]
            directory = Path(run["output_dir"])
            job = "native-bf16" if benchmark else f"{stage}/seed-{seed}/{method}"
            if not benchmark and verify_completed(directory / method, run):
                update(job, phase="completed", resumed=True)
                return
            log = root / "native-bf16.log" if benchmark else directory / f"{method}.log"
            env = dict(os.environ)
            env.update(
                CUDA_VISIBLE_DEVICES=gpu["uuid"],
                HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
            )
            if "datasets_cache" in config:
                env["HF_DATASETS_CACHE"] = config["datasets_cache"]
            command = [sys.executable, "-u", "-m", "vsraq.fake_quant_validation",
                       str(directory / "config.json"), "--method", method]
            if benchmark:
                command.append("--native-bf16-only")
            update(job, phase="starting", gpu=gpu, log=str(log))
            with log.open("a") as handle:
                process = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
                update(job, phase="running", pid=process.pid, started_at=time.time())
                returncode = process.wait()
            if returncode:
                update(job, phase="failed", returncode=returncode, finished_at=time.time())
                raise RuntimeError(f"{job} failed with exit code {returncode}; see {log}")
            if not benchmark and not verify_completed(directory / method, run):
                raise RuntimeError(f"{job} exited successfully without validated metrics")
            update(job, phase="completed", finished_at=time.time())

        def scheduled_stage(stage, *, launch_benchmark):
            queue = Queue()
            for method in stage_matrix[stage][1:]:
                for seed in config["seeds"]:
                    queue.put((seed, method))

            def quantize(gpu):
                while True:
                    try:
                        seed, method = queue.get_nowait()
                    except Empty:
                        return
                    worker(stage, seed, gpu, method)

            def benchmark(gpu):
                worker(stage, config["seeds"][0], gpu, "fp", benchmark=True)
                references_ready.result()
                quantize(gpu)

            cards = gpu_info[:-1] if launch_benchmark else gpu_info
            references_ready = Future()
            with ThreadPoolExecutor(max_workers=len(gpu_info)) as executor:
                native = executor.submit(benchmark, gpu_info[-1]) if launch_benchmark else None
                try:
                    execute_stage(stage, config["seeds"], lambda st, seed, gpu: worker(st, seed, gpu, "fp"),
                                  cards=cards)
                except Exception as exc:
                    references_ready.set_exception(exc)
                    raise
                references_ready.set_result(None)
                futures = [executor.submit(quantize, gpu) for gpu in cards]
                if native is not None:
                    futures.append(native)
                for future in futures:
                    future.result()

        try:
            for index, stage in enumerate(runs):
                status["stage"] = stage
                write_json(root / "status.json", status)
                if config.get("shared_native_bf16"):
                    scheduled_stage(stage, launch_benchmark=index == 0)
                else:
                    def run_seed(st, seed, gpu):
                        for method in stage_matrix[st]:
                            worker(st, seed, gpu, method)

                    execute_stage(stage, config["seeds"], run_seed, cards=gpu_info)
                native_scores = root / "native-bf16" / "scores.json"
                aggregate = aggregate_stage(
                    root / stage, config["seeds"], stage_matrix[stage],
                    native_bf16=json.loads(native_scores.read_text()) if config.get("shared_native_bf16") else None,
                )
                if not aggregate["complete"]:
                    raise RuntimeError(f"Refusing to advance past incomplete stage {stage}")
                write_json(root / stage / "aggregate.json", aggregate)
            status["phase"] = "completed"
        except Exception as exc:
            status.update(phase="failed", error=str(exc))
            raise
        finally:
            status["updated_at"] = time.time()
            write_json(root / "status.json", status)
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--gpus", nargs="+", required=True)
    args = parser.parse_args()
    run_campaign(args.config, args.gpus)


if __name__ == "__main__":
    main()
