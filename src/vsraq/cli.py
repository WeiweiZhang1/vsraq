"""Console entry points."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from .calibration import build_reasoning_mixture
from .config_io import environment_manifest, read_config, write_json
from .evaluate import PAPER_GENERATION_TASKS, PAPER_LIKELIHOOD_TASKS, run_lm_eval
from .quantize import run_quantization


calibration_app = typer.Typer(add_completion=False, no_args_is_help=True)
quantize_app = typer.Typer(add_completion=False, no_args_is_help=True)
evaluate_app = typer.Typer(add_completion=False, no_args_is_help=True)
routing_app = typer.Typer(add_completion=False, no_args_is_help=True)


@calibration_app.command()
def build(
    output: Path = typer.Option(Path("data/nvidia_reasoning_512.jsonl")),
    samples: int = typer.Option(512, min=3),
    seed: int = typer.Option(42),
) -> None:
    records, manifest = build_reasoning_mixture(total=samples, seed=seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    write_json(output.with_suffix(".manifest.json"), {**manifest, "environment": environment_manifest()})
    typer.echo(str(output))


@quantize_app.command()
def run(config: Path = typer.Argument(..., exists=True, readable=True)) -> None:
    typer.echo(str(run_quantization(config)))


@evaluate_app.command()
def run(
    model: str = typer.Option(...),
    output: Path = typer.Option(Path("outputs/evaluation.json")),
    category: str = typer.Option("likelihood", help="likelihood, generation, or comma-separated tasks"),
    batch_size: str = typer.Option("auto"),
    device: str = typer.Option("cuda"),
) -> None:
    tasks = {
        "likelihood": PAPER_LIKELIHOOD_TASKS,
        "generation": PAPER_GENERATION_TASKS,
    }.get(category, tuple(part.strip() for part in category.split(",") if part.strip()))
    typer.echo(str(run_lm_eval(model, output, tasks=tasks, batch_size=batch_size, device=device)))


@routing_app.command()
def run(config: Path = typer.Argument(..., exists=True, readable=True)) -> None:
    """Run routing evaluation from a YAML configuration."""
    cfg = read_config(config)
    try:
        from datasets import load_dataset
        from torch.utils.data import DataLoader
        from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorWithPadding
    except ImportError as exc:
        raise typer.BadParameter("Install vsraq[quantize] for routing evaluation") from exc
    from .routing_eval import evaluate_routing, save_routing_results

    tokenizer = AutoTokenizer.from_pretrained(cfg["fp_model"], trust_remote_code=True)
    dataset = load_dataset(
        cfg.get("dataset", "wikitext"),
        cfg.get("dataset_config", "wikitext-2-raw-v1"),
        split=cfg.get("split", "test"),
    )
    text_field = cfg.get("text_field", "text")
    usable = dataset.filter(lambda row: bool(row[text_field].strip()))
    dataset = usable.select(range(min(len(usable), int(cfg.get("samples", 32)))))
    dataset = dataset.map(
        lambda row: tokenizer(row[text_field], truncation=True, max_length=int(cfg.get("seqlen", 512))),
        remove_columns=dataset.column_names,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.get("batch_size", 1)),
        collate_fn=DataCollatorWithPadding(tokenizer),
    )
    load_kwargs = {"device_map": cfg.get("device", "auto"), "trust_remote_code": True}
    fp = AutoModelForCausalLM.from_pretrained(cfg["fp_model"], **load_kwargs)
    quant = AutoModelForCausalLM.from_pretrained(cfg["quant_model"], **load_kwargs)
    metric = evaluate_routing(
        fp,
        quant,
        loader,
        top_k=cfg.get("top_k"),
        device=cfg.get("input_device", "cuda"),
    )
    save_routing_results(metric, cfg.get("output_dir", "outputs/routing"))


def calibration_main() -> None:
    calibration_app()


def quantize_main() -> None:
    quantize_app()


def evaluate_main() -> None:
    evaluate_app()


def routing_eval_main() -> None:
    routing_app()
