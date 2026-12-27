"""bench/compare_backends.py finds the first split and measures the gaps there."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

_spec = importlib.util.spec_from_file_location(
    "compare_backends", Path(__file__).resolve().parent.parent / "bench/compare_backends.py")
cb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cb)


class _Tok:
    def decode(self, ids):
        return "".join(f"<{i}>" for i in ids)


def test_first_difference():
    assert cb.first_difference([1, 2, 3], [1, 2, 3]) is None
    assert cb.first_difference([1, 2, 3], [1, 5, 3]) == 1
    assert cb.first_difference([1, 2], [1, 2, 3]) == 2


def test_analyse_reports_the_gaps_at_the_first_split():
    vocab = 4
    ref = torch.zeros(3, vocab)
    ref[:, 0] = 5.0  # steps 0 and 1: token 0 wins clearly
    ref[2] = torch.tensor([0.0, 1.00, 0.99, 0.0])  # step 2: a near tie, fp32 picks 1
    a = ref.clone()
    b = ref.clone()
    b[2, 2] = 1.02  # b's error flips the tie to token 2
    b[0, 3] = 0.5
    runs = {"a": ({"r0": [0, 0, 1]}, {"r0": list(a)}),
            "b": ({"r0": [0, 0, 2]}, {"r0": list(b)})}
    report = cb.analyse({"r0": [9]}, runs, {"a": {"r0": ref}, "b": {"r0": ref}}, _Tok())
    (d,) = report["divergences"]
    assert d["step"] == 2 and d["pair"] == "a-vs-b"
    assert d["picks"] == {"a": 1, "b": 2, "fp32": 1}
    fp32, eb = d["at_step"]["fp32"], d["at_step"]["b"]
    assert abs(fp32["cand_gap"] - 0.01) < 1e-6  # token 1 minus token 2
    assert abs(eb["cand_gap"] + 0.02) < 1e-6
    assert abs(eb["max_abs_err_before"] - 0.5) < 1e-6
    assert abs(eb["cand_gap_err_at_t"] - 0.03) < 1e-6
    assert d["at_step"]["a"]["max_abs_err_before"] == 0.0
