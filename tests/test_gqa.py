"""SDPA with enable_gqa computes what repeat_kv followed by SDPA computed.

The model used to expand each KV head across its 7 query heads before attention; it now
lets SDPA do the grouping. These tests run the model both ways on every device present
(CPU always, MPS and CUDA when available), in fp16 and bf16 and, on CPU, fp32, and
require the same logits and the same greedy tokens.
"""

from __future__ import annotations

import contextlib

import pytest
import torch
import torch.nn.functional as torch_F
from test_model_fast import deep_tiny_model, run  # noqa: F401 - fixture

import mini_vllm.model as model_mod
from mini_vllm.config import ModelConfig
from mini_vllm.engine import LLMEngine, ModelRunner
from mini_vllm.request import SamplingParams


def devices():
    out = ["cpu"]
    if torch.backends.mps.is_available():
        out.append("mps")
    if torch.cuda.is_available():
        out.append("cuda")
    return out


CASES = [(d, t) for d in devices() for t in ("float16", "bfloat16")] + [("cpu", "float32")]
# A wrong head grouping moves logits by whole units; rounding moves them by ulps.
TOL = {"float32": 1e-5, "float16": 2e-3, "bfloat16": 2e-2}


class _ExpandFirst:
    """torch.nn.functional as model.py sees it, but with SDPA doing the old thing:
    repeat_kv the KV heads up to the query heads, then attend without enable_gqa."""

    @staticmethod
    def scaled_dot_product_attention(q, k, v, *, enable_gqa=False, **kwargs):
        assert enable_gqa, "the model is expected to ask for enable_gqa"
        n_rep = q.shape[1] // k.shape[1]
        k = model_mod.repeat_kv(k.transpose(1, 2), n_rep).transpose(1, 2)
        v = model_mod.repeat_kv(v.transpose(1, 2), n_rep).transpose(1, 2)
        return torch_F.scaled_dot_product_attention(q, k, v, **kwargs)

    def __getattr__(self, name):
        return getattr(torch_F, name)


@contextlib.contextmanager
def expand_first():
    functional = model_mod.F
    model_mod.F = _ExpandFirst()
    try:
        yield
    finally:
        model_mod.F = functional


def test_expand_first_reference_is_the_old_head_grouping():
    """Query head h reads KV head h // 7, as repeat_kv laid them out."""
    k = torch.arange(2.0).view(1, 2, 1, 1).expand(1, 2, 3, 4)  # KV head i holds i
    expanded = model_mod.repeat_kv(k.transpose(1, 2), 7).transpose(1, 2)
    assert expanded[0, :, 0, 0].tolist() == [0.0] * 7 + [1.0] * 7


@pytest.mark.parametrize(("device", "dtype"), CASES)
def test_gqa_matches_expanding_kv_first(deep_tiny_model, device, dtype):  # noqa: F811
    runner = ModelRunner(ModelConfig.from_json(deep_tiny_model), device=device,
                         dtype=dtype, num_blocks=32, block_size=4)
    # A prefill over two rows of different content, then a decode step with mixed
    # context lengths, so both the causal and the padded masks are exercised.
    prompts = [[3, 1, 4, 1, 5, 9, 2], [6, 5, 3, 5, 8, 9, 7]]
    results = {}
    for name, ctx in (("gqa", contextlib.nullcontext), ("expand", expand_first)):
        runner.reset()
        with ctx():
            prefill = run(runner, prompts).float().cpu()
            decode = runner.execute([[11], [12]], [7, 5], [[0, 1], [8, 9]]).float().cpu()
        results[name] = (prefill, decode)
    for got, want in zip(results["gqa"], results["expand"], strict=True):
        torch.testing.assert_close(got, want, rtol=TOL[dtype], atol=TOL[dtype])
        assert torch.equal(got.argmax(-1), want.argmax(-1))


ACCEL = [d for d in devices() if d != "cpu"]


@pytest.mark.slow
@pytest.mark.skipif(not ACCEL, reason="no accelerator")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_real_model_gqa_matches_expanding_kv_first(model_path, dtype):
    """Real weights on the accelerator: identical greedy tokens, close logits."""
    engine = LLMEngine(model_path, device=ACCEL[0], dtype=dtype, num_blocks=256,
                       enable_prefix_cache=False)
    prompts = ["The capital of France is", "Explain paged attention briefly.",
               "def fibonacci(n):"]

    def generate():
        for i, p in enumerate(prompts):
            params = SamplingParams(temperature=0.0, max_tokens=24)
            engine.add_request(f"r{i}", engine.encode(p), params)
        got = {}
        while engine.has_unfinished_requests():
            for out in engine.step():
                got.setdefault(out.request_id, []).extend(out.new_token_ids)
        return got

    new = generate()
    with expand_first():
        old = generate()
    assert new == old

    # Logits of one batched decode-shaped forward, both ways.
    runner = engine.runner
    tokens = [engine.encode(p) for p in prompts]
    width = max(len(t) for t in tokens)
    tokens = [t + [t[-1]] * (width - len(t)) for t in tokens]
    tables = [list(range(i * 8, i * 8 + 8)) for i in range(len(tokens))]
    runner.reset()
    a = runner.execute(tokens, [0] * len(tokens), tables, last_token_only=False).float()
    runner.reset()
    with expand_first():
        b = runner.execute(tokens, [0] * len(tokens), tables, last_token_only=False).float()
    diff = (a - b).abs().max().item()
    assert diff <= {"float16": 0.05, "bfloat16": 0.25}[dtype], diff
