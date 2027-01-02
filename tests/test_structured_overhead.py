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


def test_profile_structured_runs(tmp_path, tokenizer, monkeypatch):  # noqa: F811
    from bench import profile_structured

    model = write_model(tmp_path / "m", MODEL_VOCAB)
    tokenizer.save_pretrained(model)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "profile_structured.py", "--model", str(model), "--device", "cpu", "--dtype", "float32",
        "--batch-sizes", "1", "3", "--max-tokens", "6", "--prompt-tokens", "8",
        "--num-blocks", "64", "--trace", "--trace-after", "1", "--trace-steps", "2",
        "--label", "t", "--out", str(out),
    ])
    profile_structured.main()
    data = json.loads((out / "t_structured.json").read_text())
    assert data["imported"]["lookup_unpack"] is True
    rows = data["results"]
    assert [(r["batch"], r["constrained"]) for r in rows] == [
        (1, False), (1, True), (3, False), (3, True)]
    for r in rows:
        assert r["decode_steps"] >= 4
        assert (r["fill_ms"] > 0) == r["constrained"] and (r["advance_ms"] > 0) == r["constrained"]
        assert r["mask_gpu_span_ms"] is None  # CPU: no events
    assert (out / "t_default_b3_c.json").exists() and (out / "t_default_b3_c.txt").exists()
