"""The GPU idle meter (step 4a's gate): what counts as busy, idle, no-work, excluded."""

from __future__ import annotations

import json
import sys

import pytest
import torch
from test_metrics import client_for, make_engine, scrape, wait_ready
from test_server_fast import tiny_model  # noqa: F401 - fixture

from mini_vllm.idle import GATE_IDLE_FRACTION, GpuIdleMeter
from mini_vllm.request import SamplingParams


class ScriptedMeter(GpuIdleMeter):
    """Marks come from a list of times, so every total can be checked exactly."""

    def __init__(self, times):
        super().__init__(torch.device("cpu"))
        self.times = iter(times)

    def _mark(self):
        return next(self.times)


def test_busy_idle_no_work_and_excluded_are_kept_apart():
    m = ScriptedMeter([
        0.0, 1.0, 2.0,     # step A: launch, forward, done  -> busy 2, sampling 1
        5.0, 6.0, 7.5,     # step B, 3 s after A with work pending -> idle 3
        20.0, 20.5, 21.0,  # step C, after B left nothing to do -> no-work 12.5
        22.0, 23.0, 24.0,  # step D constrained: excluded, and the gap C->D with it
        30.0, 31.0, 32.0,  # step E: the gap D->E is excluded too
    ])
    for pending, constrained in [(True, False), (False, False), (True, False),
                                 (True, True), (True, False)]:
        m.launch()
        m.forward()
        m.done(constrained=constrained)
        m.boundary(pending)
    t = m.totals()
    assert t.steps == 4 and t.constrained_steps == 1
    assert t.busy_s == pytest.approx(2 + 2.5 + 1 + 2)
    assert t.sampling_s == pytest.approx(1 + 1.5 + 0.5 + 1)
    assert t.idle_s == pytest.approx(3) and t.idle_gaps == 1
    assert t.no_work_s == pytest.approx(12.5) and t.no_work_gaps == 1
    assert t.excluded_gap_s == pytest.approx(1 + 6)
    assert t.idle_fraction == pytest.approx(3 / (7.5 + 3))
    s = t.summary()
    assert s["gate_threshold"] == GATE_IDLE_FRACTION == 0.10
    assert s["gate_passes"] is False  # a constrained step was in the run


def test_a_boundary_without_work_anywhere_in_the_gap_makes_it_no_work():
    # Two step boundaries in one gap (the second ran no GPU work); one found no work.
    m = ScriptedMeter([0.0, 0.5, 1.0, 4.0, 4.5, 5.0])
    m.launch(); m.forward(); m.done(constrained=False)
    m.boundary(True)
    m.boundary(False)  # e.g. the server polled with nothing to do
    m.launch(); m.forward(); m.done(constrained=False)
    t = m.totals()
    assert t.idle_s == 0 and t.no_work_s == pytest.approx(3)


def test_a_step_that_never_finished_is_dropped_with_the_gap_before_it():
    m = ScriptedMeter([0.0, 0.5, 1.0, 2.0, 9.0, 9.5, 10.0])
    m.launch(); m.forward(); m.done(constrained=False); m.boundary(True)
    m.launch()  # this step raises before done()
    m.launch(); m.forward(); m.done(constrained=False); m.boundary(True)
    t = m.totals()
    assert t.steps == 2 and t.idle_s == 0 and t.no_work_s == pytest.approx(8)


def test_the_gate_passes_at_ten_percent():
    m = ScriptedMeter([0.0, 0.5, 0.9, 1.0, 1.5, 1.9])  # busy 1.8, idle 0.1 -> 5.3%
    for _ in range(2):
        m.launch(); m.forward(); m.done(constrained=False); m.boundary(True)
    assert not m.totals().summary()["gate_passes"]
    m = ScriptedMeter([0.0, 0.4, 0.8, 1.0, 1.4, 1.8])  # busy 1.6, idle 0.2 -> 11.1%
    for _ in range(2):
        m.launch(); m.forward(); m.done(constrained=False); m.boundary(True)
    assert m.totals().summary()["gate_passes"]


def run_engine(engine, prompts, max_tokens=6):
    for i, p in enumerate(prompts):
        engine.add_request(f"r{i}", p, SamplingParams(max_tokens=max_tokens, stop_token_ids=[]))
    steps = 0
    while engine.has_unfinished_requests():
        engine.step()
        steps += 1
    return steps


def test_engine_marks_every_step_and_counts_sampling_as_busy(tiny_model):  # noqa: F811
    engine = make_engine(tiny_model)
    meter = GpuIdleMeter(engine.runner.device)
    engine.idle_meter = meter
    steps = run_engine(engine, [[1, 2, 3], [4, 5]])
    t = meter.totals()
    assert t.steps == steps and t.idle_gaps == steps - 1  # work pending between all
    assert t.no_work_gaps == 0 and t.constrained_steps == 0
    assert 0 < t.sampling_s < t.busy_s
    # Nothing to do, then a new request: that gap is no-work, not idle.
    run_engine(engine, [[7, 8]])
    t = meter.totals()
    assert t.no_work_gaps == 1 and t.idle_gaps == t.steps - 2


def test_a_prefill_chunk_that_samples_nothing_is_one_step(tiny_model):  # noqa: F811
    engine = make_engine(tiny_model, prefill_chunk_tokens=4, min_prefill_chunk_tokens=1,
                         num_blocks=32)
    meter = GpuIdleMeter(engine.runner.device)
    engine.idle_meter = meter
    steps = run_engine(engine, [list(range(1, 11))], max_tokens=2)  # 3 chunks, then decode
    assert meter.totals().steps == steps


def test_constrained_steps_are_excluded(tmp_path):
    pytest.importorskip("xgrammar")
    from test_structured_output import (
        MODEL_VOCAB,
        schema_format,
        write_model,
    )
    from test_structured_output import make_engine as make_structured_engine
    from test_structured_output import tokenizer as tokenizer_fixture

    tok = tokenizer_fixture.__wrapped__()
    engine = make_structured_engine(write_model(tmp_path / "m", MODEL_VOCAB), tok)
    meter = GpuIdleMeter(engine.runner.device)
    engine.idle_meter = meter
    fmt = schema_format({"type": "boolean"})
    engine.add_request("c", [5, 6], SamplingParams(max_tokens=8), engine.grammars.get(fmt))
    engine.add_request("u", [5, 7], SamplingParams(max_tokens=30, stop_token_ids=[]))
    while engine.has_unfinished_requests():
        engine.step()
    t = meter.totals()
    assert t.constrained_steps > 0 and t.steps > 0 and t.excluded_gap_s > 0
    assert not t.summary()["gate_passes"]


def test_server_exports_idle_counters_after_warm_up(tiny_model):  # noqa: F811
    engine = make_engine(tiny_model)
    with client_for(engine, measure_gpu_idle=True) as client:
        wait_ready(client)
        for _ in range(2):
            r = client.post("/v1/chat/completions", json={
                "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})
            assert r.status_code == 200
        m = {name: v for (name, _), v in scrape(client).items()}
    assert m["mini_vllm_gpu_unconstrained_steps_total"] > 0
    assert m["mini_vllm_gpu_busy_seconds_total"] > 0
    assert m["mini_vllm_gpu_constrained_steps_total"] == 0
    # Two requests one after the other: the gap between them waited on HTTP, not work.
    assert m["mini_vllm_gpu_no_work_seconds_total"] > 0


def test_server_without_the_flag_exports_none(tiny_model):  # noqa: F811
    with client_for(make_engine(tiny_model)) as client:
        wait_ready(client)
        assert "mini_vllm_gpu_idle_seconds" not in client.get("/metrics").text


def test_gpu_idle_benchmark_runs(tmp_path, monkeypatch):
    pytest.importorskip("xgrammar")  # the tokenizer fixture comes from that module
    from test_structured_output import MODEL_VOCAB, write_model
    from test_structured_output import tokenizer as tokenizer_fixture

    from bench import gpu_idle

    model = write_model(tmp_path / "m", MODEL_VOCAB)
    tokenizer_fixture.__wrapped__().save_pretrained(model)
    monkeypatch.setattr(sys, "argv", [
        "gpu_idle.py", "--model", str(model), "--device", "cpu", "--dtype", "float32",
        "--concurrency", "1", "3", "--num-requests", "5", "--input-tokens", "4", "12",
        "--output-tokens", "2", "6", "--trials", "1", "--num-blocks", "64",
        "--out", str(tmp_path / "out"),
    ])
    gpu_idle.main()
    rows = json.loads((tmp_path / "out" / "gpu_idle.json").read_text())["results"]
    assert [r["concurrency"] for r in rows] == [1, 3]
    for r in rows:
        assert r["constrained_steps"] == 0 and r["no_work_gaps"] == 0
        # Every engine step ran GPU work; the last one's gap is still open.
        assert r["steps"] == r["engine_steps"] and r["idle_gaps"] == r["steps"] - 1
        assert 0 <= r["idle_fraction"] < 1 and r["preemptions"] == 0


def test_loadgen_reports_the_servers_idle_fraction():
    from bench import loadgen

    server = {"mini_vllm_gpu_busy_seconds_total": 9.0, "mini_vllm_gpu_idle_seconds_total": 1.0,
              "mini_vllm_gpu_sampling_seconds_total": 2.0,
              "mini_vllm_gpu_no_work_seconds_total": 30.0,
              "mini_vllm_gpu_constrained_steps_total": 0.0}
    s = loadgen.summarise([], 1.0, server, None, None)
    assert s["server_gpu_idle_frac"] == pytest.approx(0.1)
    assert s["server_gpu_no_work_s"] == 30.0  # reported, not in the fraction
    assert "server_gpu_idle_frac" not in loadgen.summarise([], 1.0, {}, None, None)
