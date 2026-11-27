"""Prepare pinned reasoning calibration windows before starting GPU workers."""

from __future__ import annotations

import argparse
import hashlib
import random
import re
from pathlib import Path
from typing import Any

import torch

from .calibration import PAPER_SOURCES
from .config_io import read_config, write_json


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(" ".join(prompt.casefold().split()).encode()).hexdigest()


def pack_sources(sources, tokenizer, samples: int, seqlen: int, seed: int):
    if samples < len(sources) or seqlen < 2:
        raise ValueError("Invalid reasoning calibration budget")
    rng = random.Random(seed)
    packed, provenance = [], []
    for index, (spec, rows) in enumerate(sources):
        quota = samples // len(sources) + int(index < samples % len(sources))
        token_ids, records = [], []
        for row_index, row in enumerate(rows):
            problem = row[spec["prompt_field"]]
            answer = row[spec["answer_field"]]
            if not isinstance(problem, str) or not isinstance(answer, str) or not problem.strip() or not answer.strip():
                continue
            ids = tokenizer(f"{problem.strip()}\n{answer.strip()}\n\n", add_special_tokens=False)["input_ids"]
            token_ids.extend(ids[:quota * seqlen - len(token_ids)])
            records.append({"stream_row": row_index, "prompt_sha256": prompt_hash(problem)})
            if len(token_ids) == quota * seqlen:
                break
        if len(token_ids) != quota * seqlen:
            raise ValueError(f"{spec['name']} did not supply {quota} full windows")
        packed.extend(torch.tensor(token_ids).reshape(quota, seqlen).unbind())
        provenance.append({"source": spec, "windows": quota, "rows": records})
    rng.shuffle(packed)
    return torch.stack(packed), provenance


def held_out_reasoning(path: Path):
    from datasets import Dataset

    return [(row["question"], row["answer"]) for row in Dataset.from_file(str(path))]


def load_prepared(config, tokenizer_path: Path):
    directory = Path(config["reasoning_data_dir"]) / f"seed-{config['seed']}"
    manifest_path = directory / "calibration.json"
    tensor_path = directory / "calibration.pt"
    if not manifest_path.is_file() or not tensor_path.is_file():
        raise FileNotFoundError(f"Missing pinned reasoning calibration in {directory}; run vsraq.reasoning_data first")
    manifest = read_config(manifest_path)
    if [source["source"]["name"] for source in manifest["sources"]] != [source.name for source in PAPER_SOURCES]:
        raise ValueError(f"Unexpected reasoning calibration sources in {manifest_path}")
    windows = torch.load(tensor_path, weights_only=True, map_location="cpu")
    expected_shape = (config["train_samples"], config["seqlen"])
    if (
        windows.dtype != torch.long or windows.shape != expected_shape or manifest["seed"] != config["seed"]
        or hashlib.sha256(windows.numpy().tobytes()).hexdigest() != manifest["tokens_sha256"]
        or hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != manifest["tokenizer_sha256"]
    ):
        raise ValueError(f"Reasoning calibration provenance or token shape mismatch in {directory}")
    return windows, manifest_path, manifest


def prepare(config: dict[str, Any], source_specs: list[dict[str, Any]]) -> None:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    base = config["base"]
    if [spec["name"] for spec in source_specs] != [source.name for source in PAPER_SOURCES]:
        raise ValueError("Provide the three NVIDIA reasoning sources in the documented order")
    for spec in source_specs:
        if not re.fullmatch(r"[a-f0-9]{40}", spec["revision"]) or not spec["split"]:
            raise ValueError(f"Expected immutable revision and explicit split for {spec['name']}")

    tokenizer = AutoTokenizer.from_pretrained(base["model"], local_files_only=True)
    heldout = {prompt_hash(question) for question, _ in held_out_reasoning(Path(base["reasoning_arrow"]))}
    for seed in config["seeds"]:
        streams = []
        for spec in source_specs:
            ds = load_dataset(
                spec["name"], spec["config"], split=spec["split"], revision=spec["revision"], streaming=True,
            )
            streams.append((spec, ds.shuffle(seed=seed, buffer_size=1024)))
        windows, sources = pack_sources(streams, tokenizer, base["train_samples"], base["seqlen"], seed)
        if any(row["prompt_sha256"] in heldout for source in sources for row in source["rows"]):
            raise ValueError(f"Exact normalized prompt overlap between calibration and held-out data, seed {seed}")
        directory = Path(base["reasoning_data_dir"]) / f"seed-{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "calibration.pt"
        temporary = directory / "calibration.pt.tmp"
        torch.save(windows, temporary)
        temporary.replace(target)
        write_json(directory / "calibration.json", {
            "seed": seed, "sources": sources, "shuffle_buffer": 1024, "shape": list(windows.shape),
            "tokens_sha256": hashlib.sha256(windows.numpy().tobytes()).hexdigest(),
            "tokenizer_sha256": hashlib.sha256((Path(base["model"]) / "tokenizer.json").read_bytes()).hexdigest(),
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("source_config", type=Path)
    args = parser.parse_args()
    prepare(read_config(args.campaign), read_config(args.source_config)["sources"])


if __name__ == "__main__":
    main()
