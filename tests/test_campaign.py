import json
import threading

import pytest

from vsraq.campaign import aggregate_stage, build_runs, execute_stage
from vsraq.config_io import read_config, write_json


def test_campaign_budget_and_fixed_evaluation(tmp_path):
    config = read_config("configs/qwen36_fake_quant_campaign.yaml")
    runs = build_runs(config, tmp_path)
    assert list(runs) == ["expanded-mxfp4", "expanded-int4", "full-mxfp4", "full-int4"]
    for stage, seeds in runs.items():
        assert list(seeds) == [42, 43, 44]
        for seed, run in seeds.items():
            assert run["seed"] == seed
            assert run["train_samples"] * run["seqlen"] == 262144
            assert run["iters"] == 1000
            assert run["eval_seed"] == 42
            assert run["eval_samples"] * (run["eval_seqlen"] - 1) == 65472
            assert not run["save_weights"]
            assert len(run["blocks"]) == (3 if stage.startswith("expanded") else 40)
            assert run["scheme"] == ("MXFP4" if stage.endswith("mxfp4") else "W4A16")
            assert run["group_size"] == (32 if stage.endswith("mxfp4") else 128)
    config["seeds"] = [42, 42]
    with pytest.raises(ValueError, match="distinct"):
        build_runs(config, tmp_path)


def test_stage_barrier_waits_for_all_seeds_and_propagates_failure():
    events = []
    lock = threading.Lock()

    def worker(stage, seed):
        with lock:
            events.append((stage, seed))

    for stage in ("pilot", "full"):
        execute_stage(stage, [42, 43, 44], worker)
    assert {stage for stage, _ in events[:3]} == {"pilot"}
    assert {stage for stage, _ in events[3:]} == {"full"}

    def fail(stage, seed):
        raise RuntimeError("quantization failed")

    with pytest.raises(RuntimeError, match="quantization failed"):
        execute_stage("pilot", [42, 43], fail)


def test_paired_aggregation_uses_same_seed_controls_and_eval_tokens(tmp_path):
    for seed, baseline, vsraq in ((42, 10.0, 9.0), (43, 12.0, 10.0), (44, 14.0, 11.0)):
        for method, ppl in (("baseline", baseline), ("vsraq", vsraq)):
            directory = tmp_path / f"seed-{seed}" / method
            write_json(directory / "manifest.json", {"test_tokens_sha256": "shared-eval"})
            write_json(directory / "metrics.json", {
                "perplexity": ppl, "nll": 1.0, "selected_blocks_jaccard": 0.9,
                "routing": {"overall_jaccard": 0.8},
            })
    summary = aggregate_stage(tmp_path, [42, 43, 44], ["baseline", "vsraq"])
    assert summary["complete"]
    assert summary["methods"]["vsraq"]["perplexity"]["mean"] == 10.0
    assert summary["methods"]["vsraq"]["perplexity"]["std"] == 1.0
    assert summary["methods"]["vsraq"]["perplexity"]["paired_delta_mean"] == -2.0
    assert summary["methods"]["vsraq"]["perplexity"]["paired_delta_std"] == 1.0
    write_json(tmp_path / "seed-44" / "vsraq" / "manifest.json", {"test_tokens_sha256": "different"})
    with pytest.raises(ValueError, match="different token windows"):
        aggregate_stage(tmp_path, [42, 43, 44], ["baseline", "vsraq"])


def test_atomic_json_failure_preserves_existing_report(tmp_path):
    target = tmp_path / "status.json"
    write_json(target, {"phase": "running"})
    with pytest.raises(TypeError):
        write_json(target, {"bad": object()})
    assert json.loads(target.read_text()) == {"phase": "running"}
    assert list(tmp_path.iterdir()) == [target]
