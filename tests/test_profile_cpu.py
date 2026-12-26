"""bench/profile_cpu.py: the timers nest correctly, the parts add up, nothing is left wrapped."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pytest
from test_server_fast import tiny_model  # noqa: F401 - fixture

import mini_vllm.engine as engine_mod
import mini_vllm.model as model_mod

SCRIPT = Path(__file__).resolve().parent.parent / "bench" / "profile_cpu.py"


@pytest.fixture(scope="module")
def prof():
    spec = importlib.util.spec_from_file_location("profile_cpu", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_timers_charge_self_time(prof, monkeypatch):
    clock = [0]
    monkeypatch.setattr(prof.time, "perf_counter_ns", lambda: clock[0])
    timers = prof.Timers()

    def inner():
        clock[0] += 20

    def outer():
        clock[0] += 10
        timed_inner()
        clock[0] += 5

    timed_inner = timers.wrap("inner", inner)
    timers.wrap("outer", outer)()
    assert dict(timers.self_ns) == {"inner": 20, "outer": 15}  # inner not counted twice
    assert dict(timers.calls) == {"inner": 1, "outer": 1}


def test_parts_add_up_and_nothing_stays_wrapped(prof, tiny_model):  # noqa: F811
    before = (model_mod.F, model_mod.repeat_kv, engine_mod.build_attn_metadata)
    args = argparse.Namespace(
        model=tiny_model, device="cpu", dtype="float32", block_size=4,
        warmup=1, steps=3, profile_steps=2, seed=0,
    )
    r = prof.profile_config(args, batch=3, context=20, trace_dir=None)

    parts = r["timer_self_us"]
    # SDPA groups the KV heads itself (enable_gqa), so repeat_kv no longer runs.
    assert "gqa_expand" not in parts
    for label in ("engine step", "scheduler", "execute", "attn_metadata", "model",
                  "decoder stack", "layer", "attention", "qkv_proj", "kv_write", "kv_gather",
                  "sdpa", "o_proj", "mlp", "norm", "rope", "embed", "lm_head",
                  "sampling", prof.WAIT):
        assert parts.get(label, 0) > 0, label
    calls = r["timer_calls_per_step"]
    layers = json.loads((Path(tiny_model) / "config.json").read_text())["num_hidden_layers"]
    assert calls["layer"] == calls["attention"] == calls["mlp"] == layers
    assert calls["qkv_proj"] == 3 * layers and calls["norm"] == 2 * layers + 1
    assert calls["engine step"] == calls[prof.WAIT] == 1
    # In every step, the parts' self times are that step's wall time, less the bit of
    # decode_step around engine.step. (Per step: medians of the parts do not add up.)
    for parts_us, wall_us in zip(r["timer_sums_us"], r["timed_steps_us"], strict=True):
        assert 0.5 * wall_us <= parts_us <= wall_us

    p = r["profiler"]
    assert p["step_us"] > 0
    assert p["accounted_us"] == pytest.approx(p["step_us"], rel=0.1)
    assert p["by_label_us"]["sdpa"]["aten"] > 0
    assert "| b3 l20 |" in prof.report([r], "test cpu")

    assert (model_mod.F, model_mod.repeat_kv, engine_mod.build_attn_metadata) == before
