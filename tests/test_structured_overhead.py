"""bench/structured_overhead.py runs end to end on CPU, on the tiny model."""

from __future__ import annotations

import json
import sys

import pytest

pytest.importorskip("xgrammar")

from test_structured_output import MODEL_VOCAB, tokenizer, write_model  # noqa: F401


def test_overhead_benchmark_runs(tmp_path, tokenizer, monkeypatch):  # noqa: F811
    from bench import structured_overhead

    model = write_model(tmp_path / "m", MODEL_VOCAB)
    tokenizer.save_pretrained(model)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "structured_overhead.py", "--model", str(model), "--device", "cpu", "--dtype", "float32",
        "--batch-sizes", "1", "2", "--max-tokens", "8", "--prompt-tokens", "8", "--trials", "1",
        "--num-blocks", "64", "--out", str(out),
    ])
    structured_overhead.main()
    rows = json.loads((out / "structured_overhead.json").read_text())["results"]
    modes = {(False, False), (True, True), (True, False)}
    assert sorted((r["batch"], r["constrained"], r["utf8_guard"]) for r in rows) == sorted(
        (b, c, g) for b in (1, 2) for c, g in modes)
    for r in rows:
        # Constrained requests cannot finish early: both runs decode the same steps.
        assert r["output_tokens"] == 8 * r["batch"]
        assert (r["mask_fill_ms_p50"] > 0) == r["constrained"]
    assert rows[0]["compile_cold_ms"] > 0 and rows[0]["utf8_guard_build_ms"] > 0
