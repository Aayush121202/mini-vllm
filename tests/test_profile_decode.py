"""bench/profile_decode.py: the labels fire, the parts add up, the model is left as found."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pytest
from test_server_fast import tiny_model  # noqa: F401 - fixture

import mini_vllm.engine as engine_mod
import mini_vllm.model as model_mod
from mini_vllm.engine import LLMEngine

SCRIPT = Path(__file__).resolve().parent.parent / "bench" / "profile_decode.py"


@pytest.fixture(scope="module")
def prof():
    spec = importlib.util.spec_from_file_location("profile_decode", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def args_for(model_path):
    return argparse.Namespace(
        model=model_path, device="cpu", dtype="float32", block_size=4,
        warmup=1, steps=2, profile_steps=2, seed=0,
    )


def test_profile_attributes_every_part_and_adds_up(prof, tiny_model):  # noqa: F811
    r = prof.profile_config(args_for(tiny_model), batch=3, context=20, trace_dir=None)

    # Each wrapped piece of a decode step shows up under its own label.
    for label in ("kv_gather", "kv_write", "sdpa", "mlp", "sampling", "qkv_proj",
                  "o_proj", "lm_head", "norm", "rope"):
        assert r["per_label_us"][label] > 0, label
    # Nothing is dropped: the labelled parts plus 'unlabelled' are the whole.
    assert sum(r["per_label_us"].values()) == pytest.approx(r["busy_us"])
    assert sum(prof.categories(r).values()) == pytest.approx(r["busy_us"])
    assert r["context_range"][0] <= 20 <= r["context_range"][1]
    assert "| 3 | 20 |" in prof.report([r])


def test_instrumentation_is_undone(prof, tiny_model):  # noqa: F811
    engine = LLMEngine(tiny_model, device="cpu", dtype="float32", num_blocks=16, block_size=4)
    model = engine.runner.model
    before = (model_mod.F, model_mod.repeat_kv, model_mod.apply_rotary,
              engine_mod.build_attn_metadata)

    with prof.instrumented(engine):
        assert model_mod.repeat_kv is not before[1]

    assert (model_mod.F, model_mod.repeat_kv, model_mod.apply_rotary,
            engine_mod.build_attn_metadata) == before
    modules = [engine.sampler, model.lm_head, *model.modules()]
    assert not any("forward" in vars(m) for m in modules), "a wrapper was left behind"
    assert "gather" not in vars(engine.runner.cache)
    assert "write" not in vars(engine.runner.cache)
    assert "schedule" not in vars(engine.scheduler)
