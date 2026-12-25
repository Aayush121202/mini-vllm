"""Chunked prefill: same tokens out, and decoding carries on between chunks."""

from __future__ import annotations

import pytest
from test_server_fast import tiny_model  # noqa: F401 - fixture

from mini_vllm.engine import LLMEngine
from mini_vllm.request import SamplingParams


def make_engine(path, chunk, num_blocks=64):
    return LLMEngine(
        path, device="cpu", dtype="float32", num_blocks=num_blocks, block_size=4,
        prefill_chunk_tokens=chunk,
    )


def params(n=6):
    return SamplingParams(max_tokens=n)


def drain(engine):
    out = {}
    while engine.has_unfinished_requests():
        for o in engine.step():
            out[o.request_id] = o.token_ids
    return out


@pytest.mark.parametrize("chunk", [1, 3, 4, 7])
def test_chunking_does_not_change_output(tiny_model, chunk):  # noqa: F811
    prompt = [(7 * i) % 64 for i in range(30)]
    results = []
    for size in (None, chunk):
        engine = make_engine(tiny_model, size)
        engine.add_request("a", prompt, params())
        engine.add_request("b", prompt[:9], params())
        results.append(drain(engine))
    assert results[0] == results[1]


def test_running_requests_decode_between_chunks(tiny_model):  # noqa: F811
    engine = make_engine(tiny_model, 8)
    engine.add_request("short", [1, 2, 3], params(20))
    engine.step()
    engine.step()  # one decode, so the token budget starts fresh
    engine.add_request("long", list(range(40)), params())

    steps = [[o.request_id for o in engine.step()] for _ in range(10)]
    # Five chunks of 8, alternating with decodes; only the last one yields a token.
    assert steps == [[], ["short"]] * 4 + [["long"], ["short", "long"]]


@pytest.mark.parametrize("action", ["abort", "preempt"])
def test_interrupting_a_partial_prefill_leaks_nothing(tiny_model, action):  # noqa: F811
    engine = make_engine(tiny_model, 8, num_blocks=16)
    engine.add_request("short", [1, 2, 3], params(30))
    engine.step()
    engine.add_request("long", list(range(48)), params())  # 12 of the 16 blocks
    engine.step()  # first chunk

    if action == "abort":
        engine.abort("long")
    else:  # 'short' grows until the pool runs out and the newer request is evicted
        engine.scheduler._preempt(engine.scheduler.running.pop())
    done = drain(engine)

    assert "short" in done and (("long" in done) == (action == "preempt"))
    assert engine.scheduler._prefilling is None
    engine.scheduler.prefix_cache.evict(engine.runner.cache.num_blocks)
    assert engine.runner.cache.allocator.num_used == 0


def test_prefill_chunks_see_only_the_blocks_they_cover(tiny_model):  # noqa: F811
    """Each step's padded context is the blocks covering start + new tokens, not the
    whole table the request was given at admission, and greedy output is unchanged."""
    prompt = [(7 * i) % 64 for i in range(30)]  # 8 blocks of 4
    reference = make_engine(tiny_model, None)
    reference.add_request("a", prompt, params())
    expected = drain(reference)

    engine = make_engine(tiny_model, 7)
    seen = []  # (start, new tokens, padded context, blocks the request holds)
    execute = engine.runner.execute

    def record(token_ids, starts, tables, **kwargs):
        held = len(engine.scheduler.block_tables["a"])
        seen.append((starts[0], len(token_ids[0]), max(map(len, tables)) * 4, held))
        return execute(token_ids, starts, tables, **kwargs)

    engine.runner.execute = record
    engine.add_request("a", prompt, params())
    assert drain(engine) == expected

    chunks = [s for s in seen if s[1] > 1]
    assert [(start, new) for start, new, _, _ in chunks] == [
        (0, 7), (7, 7), (14, 7), (21, 7), (28, 2)
    ]
    for start, new, padded, _ in seen:
        assert padded == -(-(start + new) // 4) * 4
    assert chunks[0][2] < chunks[0][3] * 4, "test did not exercise truncation"
