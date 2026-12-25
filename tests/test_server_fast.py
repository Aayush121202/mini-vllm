"""Server failure handling, on a tiny random-weight model. No download needed."""

from __future__ import annotations

import json
import threading

import pytest
from safetensors.torch import save_file

from mini_vllm.config import ModelConfig
from mini_vllm.engine import LLMEngine
from mini_vllm.model import Qwen2ForCausalLM
from mini_vllm.server import build_app


class CharTokenizer:
    eos_token_id = None

    class _Encoded:
        def __init__(self, ids):
            self.input_ids = ids

    def apply_chat_template(self, messages, **_):
        return "".join(m["content"] for m in messages)

    def __call__(self, text, **_):
        return self._Encoded([ord(c) % 64 for c in text])

    def decode(self, ids, **_):
        return "".join(chr(97 + i % 26) for i in ids)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny")
    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 32,
        "vocab_size": 64,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
    }
    (path / "config.json").write_text(json.dumps(config))
    model = Qwen2ForCausalLM(ModelConfig.from_json(path))
    save_file(model.state_dict(), path / "model.safetensors")
    return path


@pytest.fixture
def engine(tiny_model):
    engine = LLMEngine(tiny_model, device="cpu", dtype="float32", num_blocks=4, block_size=4)
    engine.tokenizer = CharTokenizer()
    return engine


@pytest.fixture
def client(engine):
    from fastapi.testclient import TestClient

    with TestClient(build_app(engine, "tiny")) as client:
        yield client


def body(content="hi", **kwargs):
    return {"messages": [{"role": "user", "content": content}], "max_tokens": 4, **kwargs}


@pytest.mark.parametrize("stream", [False, True])
def test_oversized_prompt_is_a_400(client, stream):
    response = client.post("/v1/chat/completions", json=body("x" * 17, stream=stream))
    assert response.status_code == 400


def test_failed_step_errors_the_request_and_the_server_survives(client, engine):
    real_step = engine.step

    def broken_step():
        raise RuntimeError("boom")

    engine.step = broken_step
    assert client.post("/v1/chat/completions", json=body()).status_code == 500
    assert "error" in client.post("/v1/chat/completions", json=body(stream=True)).text

    engine.step = real_step
    assert client.post("/v1/chat/completions", json=body()).status_code == 200
    assert engine.stats()["running"] == 0


def test_server_answers_while_a_step_is_running(client, engine):
    real_step = engine.step
    entered, release = threading.Event(), threading.Event()

    def slow_step():
        entered.set()
        release.wait(5)
        return real_step()

    engine.step = slow_step
    result = {}
    worker = threading.Thread(
        target=lambda: result.update(r=client.post("/v1/chat/completions", json=body()))
    )
    worker.start()
    assert entered.wait(5)
    assert client.get("/health").status_code == 200
    assert not release.is_set() and "r" not in result
    release.set()
    worker.join(10)
    assert result["r"].status_code == 200
