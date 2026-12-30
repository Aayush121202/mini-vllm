"""bench/long_context_serving.py: exact prompt lengths, shared workloads, a CPU smoke run."""

from __future__ import annotations

import argparse
import importlib.util
import random
from pathlib import Path

import pytest
from test_server_fast import tiny_model  # noqa: F401 - fixture

SCRIPT = Path(__file__).resolve().parent.parent / "bench" / "long_context_serving.py"


@pytest.fixture(scope="module")
def lcs():
    spec = importlib.util.spec_from_file_location("long_context_serving", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def char_encode(text: str) -> list[int]:
    return [ord(c) % 64 for c in text]


def args_for(model, **kw):
    base = {
        "model": model, "device": "cpu", "dtype": "float32", "num_blocks": 64, "block_size": 4,
        "max_num_seqs": 4, "prefill_chunk_tokens": 16, "cuda_graphs": False, "num_requests": 6,
        "min_prompt_tokens": 20, "max_prompt_tokens": 40, "max_tokens": 8,
    }
    base.update(kw)
    return argparse.Namespace(**base)


def test_prompt_ids_have_exact_length_and_are_deterministic(lcs):
    for length in (1, 17, 1500, 3000):
        a = lcs.make_prompt_ids(random.Random(3), length, char_encode)
        b = lcs.make_prompt_ids(random.Random(3), length, char_encode)
        assert len(a) == length
        assert a == b


def test_workload_lengths_are_in_range_and_repeatable(lcs):
    args = args_for(None, num_requests=50, min_prompt_tokens=1500, max_prompt_tokens=3000,
                    max_tokens=256)
    w = lcs.make_workload(args, char_encode, seed=1)
    assert w == lcs.make_workload(args, char_encode, seed=1)
    assert w != lcs.make_workload(args, char_encode, seed=2)
    assert all(1500 <= len(r["prompt"]) <= 3000 for r in w)
    assert all(64 <= r["max_tokens"] <= 256 for r in w)
    arrivals = [r["arrival_at_rate_1"] for r in w]
    assert arrivals == sorted(arrivals) and arrivals[0] > 0


def test_cpu_smoke_run_measures_every_request(lcs, tiny_model):  # noqa: F811
    args = args_for(tiny_model)
    engine = lcs.build_engine(args, "default")
    seen = lcs.watch_schedule(engine)
    assert lcs.warm_up(engine, args, char_encode)["captures"] == 0
    workload = lcs.make_workload(args, char_encode, seed=0)

    result = lcs.run(engine, seen, workload, rate=200.0)

    assert [r["output_tokens"] for r in result["requests"]] == [r["max_tokens"] for r in workload]
    assert [r["prompt_tokens"] for r in result["requests"]] == [len(r["prompt"]) for r in workload]
    assert len(result["ttft"]) == len(result["tpot"]) == len(workload)
    assert len(result["itl"]) == sum(r["max_tokens"] - 1 for r in workload)
    assert result["output_tokens"] == sum(r["max_tokens"] for r in workload)
    assert result["preemptions"] == 0 and result["graph_captures"] == 0
    kinds = {s["kind"] for s in result["steps"]}
    assert kinds == {"prefill", "decode"}
    # 20-40 token prompts in 16-token chunks: every prompt takes more than one chunk.
    prefills = [s for s in result["steps"] if s["kind"] == "prefill"]
    assert len(prefills) > len(workload)
    assert all(s["chunk"] <= 16 for s in prefills)

    rows = {(200.0, "default"): [result, result]}
    table = lcs.report(rows, len(workload))
    assert "near the maximum" in table and "| 200 | default |" in table
    assert "| 200 | default |" in lcs.saturation_report(rows)


def test_ttft_counts_from_the_scheduled_arrival(lcs, tiny_model):  # noqa: F811
    args = args_for(tiny_model, num_requests=4)
    engine = lcs.build_engine(args, "default")
    seen = lcs.watch_schedule(engine)
    workload = lcs.make_workload(args, char_encode, seed=0)
    rate = 1000.0
    result = lcs.run(engine, seen, workload, rate=rate)
    for r, req in zip(workload, result["requests"]):
        assert req["submitted"] == pytest.approx(r["arrival_at_rate_1"] / rate)
