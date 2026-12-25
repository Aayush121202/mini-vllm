"""CUDA-graph decode: buckets, padding that leaves real rows and real cache alone, replay.

The padding logic is tested on CPU through the same padded forward run uncaptured. The
capture tests need CUDA and skip elsewhere.
"""

from __future__ import annotations

import pytest
import torch
from test_model_fast import deep_tiny_model  # noqa: F401 - fixture

from mini_vllm.config import ModelConfig
from mini_vllm.cuda_graphs import DecodeGraphs, batch_bucket, context_bucket
from mini_vllm.engine import LLMEngine, ModelRunner
from mini_vllm.request import SamplingParams

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need CUDA")


def test_buckets():
    assert [batch_bucket(n) for n in (1, 2, 3, 5, 8, 9, 17, 24, 25, 32)] == [
        1, 2, 4, 8, 8, 16, 24, 24, 32, 32]
    assert [context_bucket(b) for b in (1, 3, 9, 16, 17, 32, 33, 129)] == [
        1, 4, 16, 16, 32, 32, 48, 144]


# A decode batch with mixed contexts: rows of 5, 9 and 14 tokens already cached.
CONTEXTS = [5, 9, 14]
BLOCK = 4


def decode_inputs():
    tables = [[2, 7], [0, 3, 9], [1, 4, 5, 6]]  # enough blocks for context + 1
    tokens = [[11], [12], [13]]
    return tokens, list(CONTEXTS), tables


def make_runner(path, dtype="float32", device="cpu", **kwargs):
    return ModelRunner(ModelConfig.from_json(path), device=device, dtype=dtype,
                       num_blocks=16, block_size=BLOCK, **kwargs)


def fill(runner, seed=0):
    g = torch.Generator().manual_seed(seed)
    for cache in (runner.cache.k_cache, runner.cache.v_cache):
        cache.copy_(torch.randn(cache.shape, generator=g).to(cache.dtype))


def test_padded_decode_matches_eager_and_leaves_real_blocks_alone(deep_tiny_model):  # noqa: F811
    eager = make_runner(deep_tiny_model)
    padded = make_runner(deep_tiny_model)
    fill(eager)
    fill(padded)
    tokens, starts, tables = decode_inputs()

    want = eager.execute(tokens, starts, tables)[:, -1, :]
    graphs = DecodeGraphs(padded.model, padded.cache, max_batch=8, max_context_tokens=128,
                          capture=False)
    got = graphs.run(tokens, starts, tables)

    bucket = next(iter(graphs.buckets.values()))
    assert (bucket.batch, bucket.blocks) == (4, 4)  # 3 rows -> 4, 4 blocks -> 4
    assert graphs.stats.padded_rows == 1
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    assert torch.equal(got.argmax(-1), want.argmax(-1))

    # The slots the real rows wrote hold the same K/V, up to the rounding a 4-row GEMM
    # does differently from a 3-row one. Every other real slot is bit-identical: the
    # padded row wrote only to the pad block.
    pad = padded.cache.pad_block
    written = [(t[s // BLOCK], s % BLOCK) for t, s in zip(tables, starts)]
    for name in ("k_cache", "v_cache"):
        a, b = getattr(eager.cache, name).clone(), getattr(padded.cache, name).clone()
        for block, offset in written:
            torch.testing.assert_close(b[:, block, offset], a[:, block, offset],
                                       rtol=1e-5, atol=1e-5)
            a[:, block, offset] = b[:, block, offset] = 0
        assert torch.equal(a[:, :pad], b[:, :pad]), name


def test_padded_context_columns_are_masked(deep_tiny_model):  # noqa: F811
    """Padding context from 4 to 16 blocks must not change a real row's logits."""
    eager = make_runner(deep_tiny_model)
    padded = make_runner(deep_tiny_model)
    fill(eager)
    fill(padded)
    tokens, starts, tables = decode_inputs()
    want = eager.execute(tokens, starts, tables)[:, -1, :]

    graphs = DecodeGraphs(padded.model, padded.cache, max_batch=8, max_context_tokens=128,
                          capture=False)
    graphs._bucket(8, 16)  # force a wider bucket than the step needs
    graphs.buckets[(4, 4)] = graphs.buckets[(8, 16)]
    got = graphs.run(tokens, starts, tables)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_cuda_graphs_flag_refuses_non_cuda(deep_tiny_model):  # noqa: F811
    with pytest.raises(ValueError, match="CUDA"):
        make_runner(deep_tiny_model, cuda_graphs=True)


def test_runner_uses_graphs_only_for_supported_decodes(deep_tiny_model, monkeypatch):  # noqa: F811
    runner = make_runner(deep_tiny_model)
    runner.graphs = DecodeGraphs(runner.model, runner.cache, max_batch=4,
                                 max_context_tokens=16, capture=False)
    calls = []
    run = runner.graphs.run
    monkeypatch.setattr(runner.graphs, "run", lambda *a: calls.append(1) or run(*a))

    runner.execute([[1, 2, 3]], [0], [[0]])  # prefill: eager
    tokens, starts, tables = decode_inputs()
    runner.execute(tokens, starts, tables)  # decode within limits: graphs
    runner.execute(tokens * 2, starts * 2, tables * 2)  # 6 rows > 4: eager
    runner.execute([[1]], [20], [[0, 1, 2, 3, 4, 5]])  # 6 blocks > 4: eager
    assert len(calls) == 1


# ---------------------------------------------------------------------------- CUDA


@cuda
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_graph_replay_matches_eager(deep_tiny_model, dtype):  # noqa: F811
    eager = make_runner(deep_tiny_model, dtype=dtype, device="cuda")
    graphed = make_runner(deep_tiny_model, dtype=dtype, device="cuda", cuda_graphs=True,
                          max_batch=8, graph_max_context=128)
    fill(eager)
    fill(graphed)
    tokens, starts, tables = decode_inputs()
    # Three steps take row 2 from position 14 to 16, past its four blocks: give every row
    # a spare block so the tables cover every position the steps reach.
    tables = [t + [spare] for t, spare in zip(tables, (10, 11, 12), strict=True)]
    for step in range(3):  # replay more than once, with the inputs changing
        want = eager.execute(tokens, starts, tables)[:, -1, :]
        got = graphed.execute(tokens, starts, tables)[:, -1, :]
        tol = 1e-5 if dtype == "float32" else 2e-3
        torch.testing.assert_close(got, want, rtol=tol, atol=tol)
        tokens = [[t[0] + 1] for t in tokens]
        starts = [s + 1 for s in starts]
    assert graphed.graphs.stats.captures == 1
    assert graphed.graphs.stats.replays == 3


@cuda
@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_graph_decode_gives_the_same_greedy_tokens(model_path, dtype):
    """A batch that shrinks as requests finish crosses several batch and context buckets."""
    prompts = [
        "The capital of France is",
        "Write a haiku about paged attention.",
        "List three prime numbers:",
        "Explain CUDA graphs in one sentence.",
        "def fibonacci(n):",
    ]
    outputs = {}
    for graphs in (False, True):
        engine = LLMEngine(model_path, device="cuda", dtype=dtype, num_blocks=256,
                           cuda_graphs=graphs)
        for i, prompt in enumerate(prompts):
            params = SamplingParams(temperature=0.0, max_tokens=12 + 10 * i)
            engine.add_request(f"r{i}", engine.encode(prompt), params)
        got = {}
        while engine.has_unfinished_requests():
            for out in engine.step():
                got.setdefault(out.request_id, []).extend(out.new_token_ids)
        outputs[graphs] = got
        if graphs:
            stats = engine.runner.graphs.stats
            assert stats.replays > 0
            assert len({b for b, _ in stats.buckets}) >= 3, stats.buckets
    assert outputs[True] == outputs[False]


def test_padding_benchmark_runs_eager_and_padded(deep_tiny_model):  # noqa: F811
    import argparse
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parent.parent / "bench" / "graph_padding.py"
    spec = importlib.util.spec_from_file_location("graph_padding", script)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    args = argparse.Namespace(model=deep_tiny_model, device="cpu", dtype="float32",
                              block_size=4, warmup=1, steps=2, seed=0, graph=False,
                              cuda_graphs=False)
    r = bench.profile_config(args, batch=3, context=20)
    assert set(r["median_us"]) == {"eager", "padded"}
    assert r["batch_bucket"] == 4 and r["padded_row_share"] == pytest.approx(0.25)
    assert 0 <= r["padded_key_share"] < 1
    assert "| 3 -> 4 | 20 |" in bench.report([r])
