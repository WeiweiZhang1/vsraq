import json

import pytest

from vsraq.calibration import example_to_text, load_jsonl_calibration


def test_calibration_schema_normalization():
    assert example_to_text({"question": "Q", "solution": "A"}) == "Q\nA"
    assert example_to_text({"prompt": "  hello  "}) == "hello"
    assert example_to_text({"irrelevant": 1}) is None


def test_jsonl_loader(tmp_path):
    path = tmp_path / "calibration.jsonl"
    path.write_text("\n".join(json.dumps({"text": value}) for value in ("a", "b")), encoding="utf-8")
    assert load_jsonl_calibration(str(path), 2) == ["a", "b"]
    with pytest.raises(ValueError):
        load_jsonl_calibration(str(path), 3)
