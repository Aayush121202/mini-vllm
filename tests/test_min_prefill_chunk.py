"""Minimum prefill chunk: the budget's leftover never becomes a tiny chunk.

The scheduler gives prefill a token budget between two decode steps. Before this rule,
when one prompt's last piece used part of the budget, the next prompt's first chunk got
whatever was left, down to a single token, and paid a whole forward pass for it.
"""

from __future__ import annotations

import pytest
import torch
from test_server_fast import tiny_model  # noqa: F401 - fixture

from mini_vllm.cache import PagedKVCache
from mini_vllm.engine import LLMEngine
from mini_vllm.request import Request, SamplingParams
from mini_vllm.scheduler import Scheduler


def make_scheduler(budget: int, minimum: int, num_blocks: int = 64) -> Scheduler:
    cache = PagedKVCache(
        num_layers=1, num_blocks=num_blocks, block_size=4, num_kv_heads=1, head_dim=1,
        dtype=torch.float32, device=torch.device("cpu"),
    )
    return Scheduler(
        cache, enable_prefix_cache=False, prefill_chunk_tokens=budget,
        min_prefill_chunk_tokens=minimum,
    )


def request(request_id: str, num_prompt_tokens: int, max_tokens: int = 50) -> Request:
    prompt = [(i * 7 + len(request_id)) % 50 for i in range(num_prompt_tokens)]
    return Request(request_id, prompt, SamplingParams(max_tokens=max_tokens))


def run(sched: Scheduler, max_steps: int = 200, could_decode: list | None = None) -> list:
    """Drive the scheduler as the engine would; return one record per step:
    ("prefill", id, chunk, uncomputed before) or ("decode", ids). If given,
    could_decode gets, per step, whether any request could have decoded."""
    log = []
    for _ in range(max_steps):
        if not sched.has_unfinished():
            break
        if could_decode is not None:
            could_decode.append(bool(sched._decodable()))
        out = sched.schedule()
        if out.is_prefill:
            req = out.requests[0]
            log.append(("prefill", req.request_id, out.num_prefill_tokens,
                        req.num_uncomputed_tokens))
            req.num_computed_tokens += out.num_prefill_tokens
            done = [req] if req.num_uncomputed_tokens == 0 else []
        else:
            log.append(("decode", tuple(r.request_id for r in out.requests)))
            for r in out.requests:
                r.num_computed_tokens = r.num_tokens
            done = out.requests
        for r in done:
            r.append_token(1)
            r.check_stop()
            if r.status.is_finished:
                sched.finish(r)
    assert not sched.has_unfinished(), "did not drain"
    return log


def prefills(log):
    return [(rid, chunk, before) for kind, *rest in log if kind == "prefill"
            for rid, chunk, before in [rest]]


def test_leftover_below_the_minimum_owes_a_decode_first():
    sched = make_scheduler(budget=16, minimum=8)
    sched.add(request("a", 4))
    sched.add(request("b", 12))
    sched.add(request("c", 20))
    log = run(sched)[:6]
    # 'a' (4) and 'b' (12) use the whole budget; then 'c' would have had 0 left. After a
    # decode it gets a full 16, leaving 0 again, so a decode comes before its last 4.
    assert log == [
        ("prefill", "a", 4, 4),
        ("prefill", "b", 12, 12),
        ("decode", ("a", "b")),
        ("prefill", "c", 16, 20),
        ("decode", ("a", "b")),
        ("prefill", "c", 4, 4),
    ]


def test_small_leftover_is_not_cut_into_a_tiny_first_chunk():
    sched = make_scheduler(budget=16, minimum=8)
    sched.add(request("a", 10))  # leaves 6, under the minimum of 8
    sched.add(request("b", 30))
    log = run(sched)
    assert log[:3] == [
        ("prefill", "a", 10, 10),
        ("decode", ("a",)),  # without the rule: ("prefill", "b", 6, 30)
        ("prefill", "b", 16, 30),
    ]


def test_leftover_at_the_minimum_is_still_used():
    sched = make_scheduler(budget=16, minimum=8)
    sched.add(request("a", 8))  # leaves exactly 8
    sched.add(request("b", 30))
    assert run(sched)[:2] == [("prefill", "a", 8, 8), ("prefill", "b", 8, 30)]


def test_lone_long_prompt_with_a_small_leftover_resets_the_budget():
    """Nothing can decode, so owing a decode would never be paid: the budget resets and
    a normal chunk runs, and the prompt finishes."""
    sched = make_scheduler(budget=16, minimum=8)
    sched.add(request("first", 13, max_tokens=1))  # finishes on its prefill, leaves 3
    sched.add(request("long", 61))
    log = run(sched)
    assert log[0] == ("prefill", "first", 13, 13)
    long_chunks = [(chunk, before) for rid, chunk, before in prefills(log) if rid == "long"]
    # Every chunk is a full budget except the prompt's own last piece: 16+16+16+13.
    assert long_chunks == [(16, 61), (16, 45), (16, 29), (13, 13)]
    # No decode could have run in between: the long prompt's chunks are back to back.
    kinds = [entry[0] for entry in log[: 1 + len(long_chunks)]]
    assert kinds == ["prefill"] * (1 + len(long_chunks))


@pytest.mark.parametrize("budget,minimum", [(16, 8), (16, 16), (12, 64), (32, 4)])
def test_no_chunk_below_the_minimum_except_a_prompts_last_piece(budget, minimum):
    sched = make_scheduler(budget=budget, minimum=minimum, num_blocks=400)
    lengths = [3, 17, 40, 9, 26, 5, 33, 12, 21, 50]
    for i, n in enumerate(lengths):
        sched.add(request(f"r{i}", n, max_tokens=1 + i % 4))
    could = []
    log = run(sched, max_steps=2000, could_decode=could)

    floor = min(minimum, budget)
    for rid, chunk, before in prefills(log):
        assert chunk <= budget
        assert chunk >= floor or chunk == before, (rid, chunk, before)
    # Every prompt was prefilled in full.
    totals = {}
    for rid, chunk, _ in prefills(log):
        totals[rid] = totals.get(rid, 0) + chunk
    assert totals == {f"r{i}": n for i, n in enumerate(lengths)}
    # Between two decodes, prefill stays within one budget; it may start a fresh budget
    # only when nothing could decode.
    spent = 0
    for entry, could_now in zip(log, could, strict=True):
        if entry[0] == "decode":
            spent = 0
            continue
        if not could_now and budget - spent < floor:
            spent = 0
        spent += entry[2]
        assert spent <= budget, (entry, spent)
    assert any(c and e[0] == "decode" for e, c in zip(log, could, strict=True))


def test_minimum_must_be_positive():
    with pytest.raises(ValueError, match="min_prefill_chunk_tokens"):
        make_scheduler(budget=16, minimum=0)


def test_minimum_does_not_change_greedy_output(tiny_model):  # noqa: F811
    prompts = {
        "a": [(7 * i) % 64 for i in range(10)],
        "b": [(5 * i + 1) % 64 for i in range(30)],
        "c": [(3 * i + 2) % 64 for i in range(19)],
    }

    def generate(chunk, minimum):
        engine = LLMEngine(
            tiny_model, device="cpu", dtype="float32", num_blocks=64, block_size=4,
            prefill_chunk_tokens=chunk, min_prefill_chunk_tokens=minimum,
        )
        chunks = []
        execute = engine.runner.execute

        def record(token_ids, starts, tables, **kwargs):
            chunks.append(len(token_ids[0]))
            return execute(token_ids, starts, tables, **kwargs)

        engine.runner.execute = record
        for rid, prompt in prompts.items():
            engine.add_request(rid, prompt, SamplingParams(max_tokens=6))
        out = {}
        while engine.has_unfinished_requests():
            for o in engine.step():
                out[o.request_id] = o.token_ids
        return out, chunks

    reference, _ = generate(None, 64)
    with_minimum, chunks = generate(16, 8)
    tiny_allowed, tiny_chunks = generate(16, 1)  # the old behaviour
    assert with_minimum == reference
    assert tiny_allowed == reference
    # The old behaviour cut a 6-token chunk from the leftover after 'a'; the rule does not.
    assert 6 in tiny_chunks and 6 not in chunks
