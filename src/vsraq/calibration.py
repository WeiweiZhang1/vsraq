"""Deterministic construction of the paper's reasoning calibration mixture."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any


@dataclass(frozen=True)
class DatasetSource:
    name: str
    config: str | None = None
    split: str = "train"


PAPER_SOURCES = (
    DatasetSource("nvidia/OpenCodeReasoning"),
    DatasetSource("nvidia/OpenScienceReasoning-2"),
    DatasetSource("nvidia/OpenMathReasoning"),
)


TEXT_FIELDS = ("text", "problem", "question", "prompt", "input", "query")
ANSWER_FIELDS = ("response", "answer", "solution", "output", "generation")


def example_to_text(example: dict[str, Any]) -> str | None:
    """Normalize heterogeneous reasoning records to calibration text."""
    primary = next((example[key] for key in TEXT_FIELDS if isinstance(example.get(key), str)), None)
    answer = next((example[key] for key in ANSWER_FIELDS if isinstance(example.get(key), str)), None)
    if primary and answer:
        return f"{primary.strip()}\n{answer.strip()}"
    value = primary or answer
    return value.strip() if value and value.strip() else None


def build_reasoning_mixture(
    *,
    total: int = 512,
    seed: int = 42,
    sources: tuple[DatasetSource, ...] = PAPER_SOURCES,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reservoir-sample an equal quota from each streaming dataset."""
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install vsraq[quantize] to build calibration data") from exc
    if total < len(sources):
        raise ValueError("total must be at least the number of sources")
    rng = random.Random(seed)
    base, remainder = divmod(total, len(sources))
    records: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for source_index, source in enumerate(sources):
        quota = base + int(source_index < remainder)
        dataset = load_dataset(source.name, source.config, split=source.split, streaming=True)
        reservoir: list[dict[str, Any]] = []
        seen = 0
        for row_index, example in enumerate(dataset):
            text = example_to_text(example)
            if not text:
                continue
            row = {"text": text, "source": source.name, "source_row": row_index}
            seen += 1
            if len(reservoir) < quota:
                reservoir.append(row)
            else:
                replacement = rng.randrange(seen)
                if replacement < quota:
                    reservoir[replacement] = row
        if len(reservoir) < quota:
            raise RuntimeError(f"{source.name} yielded only {len(reservoir)} usable examples; need {quota}")
        records.extend(reservoir)
        counts[source.name] = len(reservoir)
    rng.shuffle(records)
    manifest = {"seed": seed, "total": len(records), "counts": counts, "sampling": "per-source reservoir"}
    return records, manifest


def load_jsonl_calibration(path: str, nsamples: int = 512) -> list[str]:
    """Load the generated JSONL as the list format accepted by AutoRound."""
    import json
    from pathlib import Path

    texts: list[str] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            texts.append(text)
            if len(texts) >= nsamples:
                break
    if len(texts) < nsamples:
        raise ValueError(f"Calibration file {path} contains {len(texts)} usable records; requested {nsamples}")
    return texts
