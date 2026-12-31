"""Structured output on the real Qwen2.5-0.5B-Instruct. Requires weights."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("xgrammar")

from mini_vllm import LLMEngine, SamplingParams

pytestmark = pytest.mark.slow

PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "pattern": "^[A-Za-z ]{1,30}$"},
        "age": {"type": "integer", "minimum": 0, "maximum": 130},
        "languages": {"type": "array", "items": {"enum": ["python", "c++", "rust", "go"]},
                      "minItems": 1, "maxItems": 4},
        "employed": {"type": "boolean"},
    },
    "required": ["name", "age", "languages", "employed"],
}


@pytest.fixture(scope="module")
def engine(model_path):
    return LLMEngine(model_path, device="cpu", dtype="float32")


def test_real_vocab_and_stop_tokens(engine):
    tokenizer = engine.get_tokenizer()
    grammars = engine.grammars
    assert engine.config.vocab_size == 151936 and len(tokenizer) == 151665
    assert grammars.tokenizer_info.vocab_size == 151936
    assert tokenizer.convert_tokens_to_ids("<|im_end|>") == 151645
    assert 151645 in grammars.stop_token_ids


def test_utf8_guard_on_the_real_vocab(engine):
    from mini_vllm.structured import UTF8_REJECT, UTF8_START

    tokenizer = engine.get_tokenizer()
    guard, vocab = engine.grammars.utf8, engine.grammars.tokenizer_info.decoded_vocab
    end = guard.trans[UTF8_START].tolist()
    # Qwen has tokens that stop inside a character, and the guard follows them.
    mid = [t for t, s in enumerate(end) if s not in (UTF8_START, UTF8_REJECT)]
    assert mid
    t = mid[0]
    assert vocab[t].decode("utf-8", errors="ignore") != vocab[t].decode("utf-8", errors="replace")
    state = end[t]
    for stop in engine.grammars.stop_token_ids:
        assert guard.advance(UTF8_START, stop) == UTF8_START
        assert guard.advance(state, stop) == UTF8_REJECT  # never mid-character
    for special in ("<|im_start|>", "<|endoftext|>"):
        token_id = tokenizer.convert_tokens_to_ids(special)
        if token_id not in engine.grammars.stop_token_ids:
            assert guard.advance(UTF8_START, token_id) == UTF8_REJECT
    assert all(guard.advance(UTF8_START, t) == UTF8_REJECT for t in range(len(tokenizer), 151936))


@pytest.mark.parametrize("temperature", [0.0, 0.8])
def test_real_model_writes_schema_valid_json(engine, temperature):
    fmt = {"type": "json_schema", "json_schema": {"name": "person", "schema": PERSON}}
    prompt = engine.encode("Describe a fictional software engineer as JSON.")
    params = SamplingParams(temperature=temperature, seed=0, max_tokens=120,
                            stop_token_ids=[engine.get_tokenizer().eos_token_id])
    engine.add_request("p", prompt, params, engine.grammars.get(fmt))
    final = None
    while engine.has_unfinished_requests():
        for out in engine.step():
            if out.finished:
                final = out
    assert final.finish_reason == "stop", final
    value = json.loads(engine.get_tokenizer().decode(final.token_ids, skip_special_tokens=True))
    assert set(value) == set(PERSON["properties"])
    assert 0 <= value["age"] <= 130 and isinstance(value["employed"], bool)
    assert 1 <= len(value["languages"]) <= 4


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_real_model_respects_length_bounds(engine, temperature):
    schema = {"type": "object", "properties": {
        "motto": {"type": "string", "minLength": 3, "maxLength": 24},
        "tags": {"type": "array", "items": {"type": "string", "maxLength": 8},
                 "minItems": 1, "maxItems": 3}}, "required": ["motto", "tags"]}
    fmt = {"type": "json_schema", "json_schema": {"name": "m", "schema": schema}}
    prompt = engine.encode("Write a motto and some tags for a coffee shop, as JSON.")
    params = SamplingParams(temperature=temperature, seed=0, max_tokens=120)
    engine.add_request("m", prompt, params, engine.grammars.get(fmt))
    final = None
    while engine.has_unfinished_requests():
        for out in engine.step():
            if out.finished:
                final = out
    assert final.finish_reason == "stop", final
    vocab = engine.grammars.tokenizer_info.decoded_vocab
    text = b"".join(vocab[t] for t in final.token_ids[:-1]).decode("utf-8")  # strict
    value = json.loads(text)  # strict: no raw control characters
    assert 3 <= len(value["motto"]) <= 24
    assert 1 <= len(value["tags"]) <= 3 and all(len(t) <= 8 for t in value["tags"])
