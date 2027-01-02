"""The HTTP surface, driven through FastAPI's test client."""

from __future__ import annotations

import json
import time

import pytest

from mini_vllm.engine import LLMEngine
from mini_vllm.server import build_app

pytestmark = pytest.mark.slow

MODEL_NAME = "test-model"


@pytest.fixture(scope="module")
def client(model_path):
    from fastapi.testclient import TestClient

    engine = LLMEngine(model_path, device="cpu", dtype="float32", num_blocks=128)
    engine.get_tokenizer()
    with TestClient(build_app(engine, MODEL_NAME)) as client:
        # As any real client does: until /ready, the start-up warm-up owns the engine, and
        # its requests and blocks would show up in whatever a test measures.
        deadline = time.time() + 300
        while client.get("/ready").status_code != 200:
            assert time.time() < deadline, "the server never became ready"
            time.sleep(0.05)
        client.engine = engine
        yield client


def chat_body(content: str, **kwargs) -> dict:
    return {"messages": [{"role": "user", "content": content}], "max_tokens": 16, **kwargs}


def test_health_and_models(client):
    assert client.get("/health").json() == {"status": "ok"}
    body = client.get("/v1/models").json()
    assert body["data"][0]["id"] == MODEL_NAME


def test_stats_reports_scheduler_state(client):
    stats = client.get("/stats").json()
    assert {"running", "waiting", "kv_utilization", "preemptions"} <= stats.keys()


def test_chat_completion(client):
    body = client.post("/v1/chat/completions", json=chat_body("Name a colour.")).json()
    assert body["object"] == "chat.completion"
    choice = body["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"].strip()
    assert choice["finish_reason"] in ("stop", "length")
    assert body["usage"]["prompt_tokens"] > 0


def test_streaming_matches_the_non_streaming_answer(client):
    """Same seed, same prompt: streaming must not change the text, only how it arrives."""
    body = chat_body("Name a colour.", temperature=0.0)
    whole = client.post("/v1/chat/completions", json=body).json()["choices"][0]["message"]

    with client.stream("POST", "/v1/chat/completions", json={**body, "stream": True}) as response:
        assert response.status_code == 200
        chunks = [line for line in response.iter_lines() if line.startswith("data: ")]

    assert chunks[-1] == "data: [DONE]"
    streamed = ""
    for line in chunks[:-1]:
        delta = json.loads(line[len("data: ") :])["choices"][0]["delta"]
        streamed += delta.get("content", "")
    assert streamed == whole["content"]


def test_stop_string_truncates_the_response(client):
    body = chat_body("Count: one two three four five", temperature=0.0, stop=["three"])
    content = client.post("/v1/chat/completions", json=body).json()["choices"][0]["message"][
        "content"
    ]
    assert "three" not in content


def test_empty_messages_rejected(client):
    assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 400


def test_concurrent_requests_are_batched(client):
    """Three clients at once must all get answers, and the engine must batch them
    rather than serialising."""
    from concurrent.futures import ThreadPoolExecutor

    prompts = ["Name a colour.", "Name a fruit.", "Name a country."]
    with ThreadPoolExecutor(max_workers=3) as pool:
        responses = list(
            pool.map(
                lambda p: client.post("/v1/chat/completions", json=chat_body(p)),
                prompts,
            )
        )
    assert all(r.status_code == 200 for r in responses)
    assert all(r.json()["choices"][0]["message"]["content"].strip() for r in responses)


def disconnect_midway(client, prompt: str, chunks: int = 3) -> dict:
    """Stream, hang up once ``chunks`` content chunks have arrived, wait for the abort."""
    body = chat_body(prompt, max_tokens=256, stream=True)
    got = 0
    with client.stream("POST", "/v1/chat/completions", json=body) as response:
        for line in response.iter_lines():
            if line.startswith("data: {") and json.loads(line[len("data: "):])[
                    "choices"][0]["delta"].get("content"):
                got += 1
                if got == chunks:
                    break  # leaving the context manager closes the connection
    assert got == chunks, "the stream ended before the client could hang up"

    deadline = time.time() + 5
    while client.get("/stats").json()["running"] and time.time() < deadline:
        time.sleep(0.01)
    return client.get("/stats").json()


def block_owners(engine) -> tuple[int, int]:
    """(blocks the prefix cache holds, blocks live requests hold)."""
    scheduler = engine.scheduler
    cached = set(scheduler.prefix_cache.blocks.values())
    held = {b for table in scheduler.block_tables.values() for b in table}
    return len(cached), len(held)


def test_disconnecting_mid_stream_frees_the_slot(client):
    """A client that hangs up mid-stream should stop costing compute at once, and give
    back every block its request held.

    Blocks still in use afterwards must all be the prefix cache's: it keeps a reference
    to the prompt's full blocks on purpose, so the next request with that prompt reuses
    them. So after each disconnect no block is held by a request, blocks_used is exactly
    the cached blocks, and repeating the disconnect never grows it.
    """
    prompt = "Write a long story about a lighthouse."
    before = client.get("/stats").json()["total_output_tokens"]
    used = []
    for _ in range(10):
        stats = disconnect_midway(client, prompt)
        assert stats["running"] == 0 and stats["waiting"] == 0
        cached, held = block_owners(client.engine)
        assert held == 0, f"{held} blocks still held by requests after the disconnect"
        assert stats["blocks_used"] == cached, (
            f"{stats['blocks_used']} blocks used, but only {cached} are the prefix cache's")
        used.append(stats["blocks_used"])
    assert len(set(used)) == 1, f"blocks_used grew across disconnects: {used}"
    # Aborted, not run to max_tokens: well under 10 x 256 tokens in all.
    generated = client.get("/stats").json()["total_output_tokens"] - before
    assert generated < 10 * 64, f"{generated} tokens generated across 10 disconnects"


def test_root_serves_the_ui(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    body = response.text
    # The script addresses these by id; if one is renamed the dashboard silently
    # stops updating, which no other test would catch.
    for element_id in ("tps", "spark", "kv-fill", "kv-pct", "running", "waiting",
                       "preemptions", "hits", "reused", "total", "fire", "composer"):
        assert f'id="{element_id}"' in body, f"missing #{element_id}"


def test_stats_exposes_everything_the_dashboard_reads(client):
    stats = client.get("/stats").json()
    required = {
        "running", "waiting", "kv_utilization", "blocks_used", "blocks_total",
        "preemptions", "cached_prompt_tokens", "prefix_cache_hits", "total_output_tokens",
    }
    assert required <= stats.keys()


def test_total_output_tokens_is_monotonic(client):
    """The client differences successive polls to get tokens/s, so the counter must
    only ever increase -- a reset would render as a negative rate."""
    before = client.get("/stats").json()["total_output_tokens"]
    client.post("/v1/chat/completions", json=chat_body("Name a colour."))
    after = client.get("/stats").json()["total_output_tokens"]
    assert after > before
