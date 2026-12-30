"""Server metrics, readiness, backpressure and usage, on a tiny random-weight model."""

from __future__ import annotations

import json
import logging
import threading

import pytest
import torch
from prometheus_client.parser import text_string_to_metric_families
from test_server_fast import CharTokenizer, tiny_model  # noqa: F401 - fixture

import mini_vllm.server as server_mod
from mini_vllm.cuda_graphs import batch_bucket, context_bucket
from mini_vllm.engine import LLMEngine
from mini_vllm.server import build_app, warm_up_engine

MAX_TOKENS = 4


def make_engine(model, **kw) -> LLMEngine:
    kwargs = {"device": "cpu", "dtype": "float32", "num_blocks": 16, "block_size": 4,
              "max_num_seqs": 4}
    kwargs.update(kw)
    engine = LLMEngine(model, **kwargs)
    engine.tokenizer = CharTokenizer()
    return engine


def client_for(engine, **kw):
    from fastapi.testclient import TestClient

    return TestClient(build_app(engine, "tiny", **kw))


def body(content="hello", **kw):
    return {"messages": [{"role": "user", "content": content}], "max_tokens": MAX_TOKENS, **kw}


def wait_ready(client) -> None:
    for _ in range(400):
        if client.get("/ready").status_code == 200:
            return
        threading.Event().wait(0.025)
    raise AssertionError("server never became ready")


def scrape(client) -> dict:
    """{(name, labels as a sorted tuple): value} for every sample."""
    text = client.get("/metrics").text
    out = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            out[(sample.name, tuple(sorted(sample.labels.items())))] = sample.value
    return out


def stream_events(response) -> list:
    events = []
    for line in response.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            events.append(json.loads(line[len("data: "):]))
    return events


def test_metrics_count_requests_tokens_and_steps(tiny_model):  # noqa: F811
    engine = make_engine(tiny_model)
    with client_for(engine) as client:
        n = 3
        for _ in range(n):
            assert client.post("/v1/chat/completions", json=body()).status_code == 200
        m = scrape(client)

    assert m[("mini_vllm_requests_total", (("finish_reason", "length"),))] == n
    assert m[("mini_vllm_time_to_first_token_seconds_count", ())] == n
    assert m[("mini_vllm_time_per_output_token_seconds_count", ())] == n
    assert m[("mini_vllm_e2e_request_latency_seconds_count", ())] == n
    # Every token after a request's first is one inter-token gap.
    assert m[("mini_vllm_inter_token_latency_seconds_count", ())] == n * (MAX_TOKENS - 1)
    assert m[("mini_vllm_request_output_tokens_sum", ())] == n * MAX_TOKENS
    assert m[("mini_vllm_request_prompt_tokens_sum", ())] == n * len("hello")
    # Engine counters start at zero after warm-up, so they count traffic only.
    assert m[("mini_vllm_total_output_tokens_total", ())] == n * MAX_TOKENS
    assert m[("mini_vllm_preemptions_total", ())] == 0
    assert m[("mini_vllm_graph_captures_total", ())] == 0
    assert m[("mini_vllm_ready", ())] == 1
    assert m[("mini_vllm_running", ())] == 0
    assert m[("mini_vllm_blocks_total", ())] == 16
    # One prefill per request (prompts fit one chunk), and decode steps for the rest.
    assert m[("mini_vllm_engine_step_seconds_count", (("kind", "prefill"),))] == n
    assert m[("mini_vllm_engine_step_seconds_count", (("kind", "decode"),))] >= MAX_TOKENS - 1


def test_ready_is_503_until_warm_up_finishes(tiny_model, monkeypatch):  # noqa: F811
    release = threading.Event()
    real = server_mod.warm_up_engine

    def slow_warm_up(engine):
        assert release.wait(10)
        return real(engine)

    monkeypatch.setattr(server_mod, "warm_up_engine", slow_warm_up)
    engine = make_engine(tiny_model)
    with client_for(engine) as client:
        assert client.get("/health").status_code == 200
        r = client.get("/ready")
        assert r.status_code == 503
        assert scrape(client)[("mini_vllm_ready", ())] == 0
        release.set()
        wait_ready(client)
        r = client.get("/ready")
        assert r.json()["warm_up"]["prefill_tokens"] == engine.scheduler.max_seq_len


def test_warm_up_runs_the_longest_prefill_and_each_batch_then_empties_the_cache(
    tiny_model,  # noqa: F811
):
    engine = make_engine(tiny_model, num_blocks=16, block_size=4, max_num_seqs=4)
    report = warm_up_engine(engine)

    assert report["prefill_tokens"] == engine.scheduler.max_seq_len == 64
    # Batch b needs b * ceil((1 + 2b + 2) / 4) blocks: 1 -> 2, 2 -> 4, 4 -> 12; all fit.
    assert report["decode_batches"] == [1, 2, 4]
    assert "graph_captures" not in report  # no graphs on CPU
    assert not engine.has_unfinished_requests()
    assert engine.scheduler.prefix_cache.blocks == {}
    assert engine.runner.cache.allocator.num_used == 0


def test_warm_up_skips_batches_the_pool_cannot_hold(tiny_model):  # noqa: F811
    engine = make_engine(tiny_model, num_blocks=4, block_size=4, max_num_seqs=32)
    report = warm_up_engine(engine)
    assert report["prefill_tokens"] == 16
    assert report["decode_batches"] == [1, 2]


def test_warm_up_is_not_tripped_by_a_replaced_step(tiny_model):  # noqa: F811
    engine = make_engine(tiny_model)

    def broken():
        raise RuntimeError("boom")

    engine.step = broken
    warm_up_engine(engine)  # uses the class's step, so it does not raise


def test_streamed_usage_comes_from_the_engine(tiny_model):  # noqa: F811
    engine = make_engine(tiny_model)
    with client_for(engine) as client:
        wait_ready(client)
        before = engine.stats()["total_output_tokens"]
        r = client.post("/v1/chat/completions",
                        json=body(stream=True, stream_options={"include_usage": True}))
        made = engine.stats()["total_output_tokens"] - before
        plain = client.post("/v1/chat/completions", json=body(stream=True))
        whole = client.post("/v1/chat/completions", json=body()).json()

    events = stream_events(r)
    last = events[-1]
    assert last["choices"] == []
    assert last["usage"] == {"prompt_tokens": 5, "completion_tokens": made,
                             "total_tokens": 5 + made}
    assert made == MAX_TOKENS
    assert all("usage" not in e for e in events[:-1])
    assert all("usage" not in e for e in stream_events(plain))
    assert whole["usage"] == {"prompt_tokens": 5, "completion_tokens": MAX_TOKENS,
                              "total_tokens": 5 + MAX_TOKENS}


def test_backpressure_refuses_with_429_then_accepts_again(tiny_model, monkeypatch):  # noqa: F811
    release = threading.Event()
    real = server_mod.warm_up_engine

    def held_warm_up(engine):
        assert release.wait(10)
        return real(engine)

    # While warm-up holds the engine thread, an accepted request stays waiting.
    monkeypatch.setattr(server_mod, "warm_up_engine", held_warm_up)
    engine = make_engine(tiny_model)
    with client_for(engine, max_waiting=1) as client:
        result = {}
        first = threading.Thread(
            target=lambda: result.update(r=client.post("/v1/chat/completions", json=body()))
        )
        first.start()
        for _ in range(200):
            if any(m == engine.add_request for m, *_ in client.app.state.async_engine._commands):
                break
            threading.Event().wait(0.01)

        refused = client.post("/v1/chat/completions", json=body())
        assert refused.status_code == 429
        assert refused.headers["retry-after"] == "1"

        release.set()
        first.join(10)
        assert result["r"].status_code == 200
        assert client.post("/v1/chat/completions", json=body()).status_code == 200
        m = scrape(client)
    assert m[("mini_vllm_requests_rejected_total", (("reason", "queue_full"),))] == 1
    assert m[("mini_vllm_requests_total", (("finish_reason", "length"),))] == 2


def test_too_long_prompt_counts_as_rejected(tiny_model):  # noqa: F811
    engine = make_engine(tiny_model, num_blocks=4, block_size=4)
    with client_for(engine) as client:
        assert client.post("/v1/chat/completions", json=body("x" * 17)).status_code == 400
        m = scrape(client)
    assert m[("mini_vllm_requests_rejected_total", (("reason", "prompt_too_long"),))] == 1


def test_one_json_log_line_per_request(tiny_model, caplog):  # noqa: F811
    engine = make_engine(tiny_model)
    with caplog.at_level(logging.INFO, logger="mini_vllm.server"), client_for(engine) as client:
        response = client.post("/v1/chat/completions", json=body()).json()
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("request ")]
    assert len(lines) == 1
    record = json.loads(lines[0][len("request "):])
    assert record["request_id"] == response["id"]
    assert record["prompt_tokens"] == 5 and record["completion_tokens"] == MAX_TOKENS
    assert record["finish_reason"] == "length" and record["preemptions"] == 0
    assert 0 < record["ttft"] <= record["e2e"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need CUDA")
def test_warm_up_records_every_graph_bucket_and_none_after(tiny_model):  # noqa: F811
    engine = LLMEngine(tiny_model, device="cuda", dtype="float16", num_blocks=64,
                       block_size=4, max_num_seqs=8, cuda_graphs=True)
    engine.tokenizer = CharTokenizer()
    graphs = engine.runner.graphs
    batches = {batch_bucket(n) for n in range(1, 9)}
    blocks = {context_bucket(b) for b in range(1, graphs.max_blocks + 1)}
    with client_for(engine) as client:
        wait_ready(client)
        assert set(graphs.buckets) == {(b, c) for b in batches for c in blocks}
        threads = [
            threading.Thread(target=client.post, args=("/v1/chat/completions",),
                             kwargs={"json": body("y" * (10 + 7 * i))})
            for i in range(6)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        m = scrape(client)
    assert m[("mini_vllm_graph_captures_total", ())] == 0
    assert m[("mini_vllm_requests_total", (("finish_reason", "length"),))] == 6


def test_ignore_eos_drops_the_stop_token_only_when_asked():
    from mini_vllm.server import ChatCompletionRequest

    base = {"messages": [{"role": "user", "content": "x"}]}
    assert ChatCompletionRequest(**base).to_sampling_params(7).stop_token_ids == [7]
    assert ChatCompletionRequest(**base, ignore_eos=True).to_sampling_params(7).stop_token_ids == []
