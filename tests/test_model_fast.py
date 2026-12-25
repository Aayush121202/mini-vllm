"""Model-level changes made for speed: they must not change a single output bit."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

import mini_vllm.model as model_mod
from mini_vllm.config import ModelConfig
from mini_vllm.engine import ModelRunner
from mini_vllm.model import Qwen2ForCausalLM

LAYERS = 3


@pytest.fixture(scope="module")
def deep_tiny_model(tmp_path_factory):
    """A random Qwen2-shaped model with more than one layer, so per-layer work shows."""
    path = tmp_path_factory.mktemp("deep_tiny")
    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 32,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 64,
        "vocab_size": 64,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
    }
    (path / "config.json").write_text(json.dumps(config))
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(ModelConfig.from_json(path))
    # Non-trivial norm weights, so a norm that dropped its weight would be caught.
    for name, p in model.named_parameters():
        if name.endswith("layernorm.weight") or name == "model.norm.weight":
            p.data.uniform_(0.5, 1.5)
    save_file(model.state_dict(), path / "model.safetensors")
    return path


def run(runner, tokens, start=0):
    """Logits for every position of ``tokens``, one row per sequence."""
    tables = [list(range(i * 8, i * 8 + 8)) for i in range(len(tokens))]
    return runner.execute(tokens, [start] * len(tokens), tables, last_token_only=False)


def test_rope_tables_are_looked_up_once_per_forward(deep_tiny_model, monkeypatch):
    runner = ModelRunner(ModelConfig.from_json(deep_tiny_model), device="cpu",
                         dtype="float32", num_blocks=32, block_size=4)
    rotary = runner.model.model.rotary
    lookups = []
    forward = rotary.forward
    monkeypatch.setattr(rotary, "forward", lambda *a: lookups.append(1) or forward(*a))
    applied = []
    apply = model_mod.apply_rotary
    monkeypatch.setattr(model_mod, "apply_rotary", lambda *a: applied.append(1) or apply(*a))

    run(runner, [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    assert len(lookups) == 1
    assert len(applied) == LAYERS


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_shared_rope_tables_match_per_layer_lookup(deep_tiny_model, monkeypatch, dtype):
    """Looking the tables up once gives bit-identical logits to looking them up per layer."""
    runner = ModelRunner(ModelConfig.from_json(deep_tiny_model), device="cpu",
                         dtype=dtype, num_blocks=32, block_size=4)
    tokens = [[3, 1, 4, 1, 5, 9, 2], [6, 5, 3, 5, 8, 9, 7]]
    shared = run(runner, tokens, start=0)

    # The old code: every layer indexed the fp32 tables by position and cast them itself.
    rotary = runner.model.model.rotary
    seen = {}
    forward = rotary.forward

    def remember(positions, dtype):
        seen["positions"] = positions
        return forward(positions, dtype)

    def per_layer(q, k, cos, sin):
        positions = seen["positions"]
        cos = rotary.cos_cached[positions].to(q.dtype).unsqueeze(2)
        sin = rotary.sin_cached[positions].to(q.dtype).unsqueeze(2)
        rot = model_mod.rotate_half
        return (q * cos) + (rot(q) * sin), (k * cos) + (rot(k) * sin)

    monkeypatch.setattr(rotary, "forward", remember)
    monkeypatch.setattr(model_mod, "apply_rotary", per_layer)
    runner.reset()
    old = run(runner, tokens, start=0)
    assert torch.equal(shared, old)
