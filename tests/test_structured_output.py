"""Structured output (xgrammar): schema checks, cache, masks, sampler order, engine.

No download: a tiny random-weight model and a small byte-level BPE tokenizer trained
here, with <|im_end|> as its only special token. The model's vocab (320) is wider than
the tokenizer's (293), as Qwen's is, so the padding ids must be masked too.
"""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

xgr = pytest.importorskip("xgrammar")

from mini_vllm.config import ModelConfig
from mini_vllm.engine import LLMEngine
from mini_vllm.model import Qwen2ForCausalLM
from mini_vllm.request import SamplingParams
from mini_vllm.sampler import Sampler
from mini_vllm.structured import (
    UTF8_AFTER_E0,
    UTF8_AFTER_ED,
    UTF8_AFTER_F0,
    UTF8_AFTER_F4,
    UTF8_NEED1,
    UTF8_NEED2,
    UTF8_NEED3,
    UTF8_REJECT,
    UTF8_START,
    GrammarCache,
    SchemaError,
    TokenMasker,
    Utf8Guard,
    apply_token_mask,
    check_schema,
    dropped_token_ids,
    parse_response_format,
    schema_key,
)

MODEL_VOCAB = 320


def schema_format(schema) -> dict:
    return {"type": "json_schema", "json_schema": {"name": "t", "schema": schema}}


@pytest.fixture(scope="module")
def tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<|im_end|>"], show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    corpus = ['{"name": "alice", "age": 30, "ok": true}', '{"color": "red"}', "[1, 2, 3]",
              "hello world"] * 50
    tk.train_from_iterator(corpus, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>")
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}\n{% endfor %}"
    assert len(tok) < MODEL_VOCAB
    return tok


def write_model(path, vocab):
    config = {
        "architectures": ["Qwen2ForCausalLM"], "hidden_size": 16, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 1, "intermediate_size": 32,
        "vocab_size": vocab, "max_position_embeddings": 512, "tie_word_embeddings": False,
    }
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config))
    torch.manual_seed(0)
    save_file(Qwen2ForCausalLM(ModelConfig.from_json(path)).state_dict(), path / "model.safetensors")
    return path


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    return write_model(tmp_path_factory.mktemp("structured"), MODEL_VOCAB)


def make_engine(model_path, tokenizer, **kwargs):
    kwargs = {"num_blocks": 128, "block_size": 16, "max_num_seqs": 8, **kwargs}
    engine = LLMEngine(model_path, device="cpu", dtype="float32", **kwargs)
    engine.tokenizer = tokenizer
    return engine


@pytest.fixture
def engine(model_path, tokenizer):
    return make_engine(model_path, tokenizer)


@pytest.fixture(scope="module")
def cache(tokenizer):
    return GrammarCache(tokenizer, MODEL_VOCAB)


def accepts(cache, schema, text) -> bool:
    matcher = cache.matcher(cache.get(schema_format(schema)))
    return matcher.accept_string(text) and matcher.is_completed()


def run(engine, requests):
    """requests: (id, prompt ids, params, response_format) -> {id: RequestOutput}."""
    for rid, prompt, params, fmt in requests:
        engine.add_request(rid, prompt, params, grammar=engine.grammars.get(fmt))
    final = {}
    while engine.has_unfinished_requests():
        for out in engine.step():
            if out.finished:
                final[out.request_id] = out
    return final


def text_of(tokenizer, out) -> str:
    return tokenizer.decode(out.token_ids, skip_special_tokens=True)


# --------------------------------------------------------------- schema checks


# Each supported keyword, with a value that meets it and one that breaks it. If an
# xgrammar upgrade stops enforcing one, this fails rather than the server going quiet.
ENFORCED = {
    "type": ({"type": "integer"}, "5", '"x"'),
    "type list": ({"type": ["integer", "null"]}, "null", '"x"'),
    "enum": ({"enum": ["a", 1]}, '"a"', '"b"'),
    "const": ({"const": "abc"}, '"abc"', '"abd"'),
    "required": ({"type": "object", "properties": {"a": {"type": "integer"}},
                  "required": ["a"]}, '{"a": 1}', "{}"),
    "additionalProperties false": (
        {"type": "object", "properties": {"a": {"type": "integer"}}, "additionalProperties": False},
        '{"a": 1}', '{"a": 1, "b": 2}'),
    "additionalProperties schema": (
        {"type": "object", "additionalProperties": {"type": "integer"}}, '{"x": 1}', '{"x": "s"}'),
    "unevaluatedProperties": (
        {"type": "object", "properties": {"a": {"type": "integer"}}, "unevaluatedProperties": False},
        '{"a": 1}', '{"a": 1, "b": 2}'),
    "propertyNames": ({"type": "object", "propertyNames": {"pattern": "^.{0,2}$"}},
                      '{"ab": 1}', '{"abcdef": 1}'),
    "minProperties": ({"type": "object", "properties": {"a": {"type": "integer"}},
                       "minProperties": 1}, '{"a": 1}', "{}"),
    "maxProperties": ({"type": "object", "additionalProperties": {"type": "integer"},
                       "maxProperties": 1}, '{"a": 1}', '{"a": 1, "b": 2}'),
    "pattern": ({"type": "string", "pattern": "^[a-z]+$"}, '"abc"', '"ab1"'),
    "pattern as a length bound": ({"type": "string", "pattern": "^.{2,3}$"}, '"abc"', '"abcd"'),
    "pattern blocks control bytes": ({"type": "string", "pattern": "^.{0,6}$"}, '"ab"', '"a\x19"'),
    "minLength": ({"type": "string", "minLength": 2}, '"ab"', '"a"'),
    "maxLength": ({"type": "string", "maxLength": 3}, '"abc"', '"abcd"'),
    "maxLength counts characters": ({"type": "string", "maxLength": 2}, '"éé"', '"ééé"'),
    "propertyNames maxLength": ({"type": "object", "propertyNames": {"maxLength": 2},
                                 "minProperties": 1}, '{"ab": 1}', '{"abc": 1}'),
    "format date": ({"type": "string", "format": "date"}, '"2020-01-02"', '"yesterday"'),
    "format email": ({"type": "string", "format": "email"}, '"a@b.co"', '"no"'),
    "minimum": ({"type": "integer", "minimum": 3}, "3", "2"),
    "maximum": ({"type": "integer", "maximum": 9}, "9", "10"),
    "exclusiveMinimum": ({"type": "number", "exclusiveMinimum": 0}, "1.5", "0"),
    "exclusiveMaximum": ({"type": "integer", "exclusiveMaximum": 5}, "4", "5"),
    "multipleOf": ({"type": "integer", "multipleOf": 7}, "14", "15"),
    "items": ({"type": "array", "items": {"type": "integer"}}, "[1, 2]", '[1, "x"]'),
    "prefixItems": ({"type": "array", "prefixItems": [{"type": "integer"}, {"type": "string"}],
                     "items": False}, '[1, "x"]', '["x", 1]'),
    "minItems": ({"type": "array", "items": {"type": "integer"}, "minItems": 2}, "[1, 2]", "[1]"),
    "maxItems": ({"type": "array", "items": {"type": "integer"}, "maxItems": 1}, "[1]", "[1, 2]"),
    "anyOf": ({"anyOf": [{"type": "integer"}, {"type": "boolean"}]}, "true", '"x"'),
    "local $ref": ({"$defs": {"n": {"type": "integer"}}, "$ref": "#/$defs/n"}, "3", '"x"'),
}


@pytest.mark.parametrize("name", list(ENFORCED))
def test_supported_keyword_is_enforced(cache, name):
    schema, good, bad = ENFORCED[name]
    check_schema(schema)
    assert accepts(cache, schema, good), f"{name}: valid value rejected"
    assert not accepts(cache, schema, bad), f"{name}: invalid value accepted"


# Compiled by xgrammar 0.2.9 without being enforced (or enforced wrongly): refused.
UNSUPPORTED = {
    "uniqueItems": {"type": "array", "uniqueItems": True},
    "not": {"not": {"type": "string"}},
    "if/then": {"if": {"type": "string"}, "then": {"maxLength": 3}},
    "dependentRequired": {"type": "object", "properties": {"a": {}, "b": {}},
                          "dependentRequired": {"a": ["b"]}},
    "dependentSchemas": {"type": "object", "dependentSchemas": {"a": {"required": ["b"]}}},
    "oneOf": {"oneOf": [{"type": "integer"}, {"type": "number"}]},
    "allOf": {"allOf": [{"type": "integer"}, {"minimum": 2}]},
    "contains": {"type": "array", "contains": {"type": "integer"}},
    "patternProperties": {"type": "object", "patternProperties": {"^x": {"type": "integer"}}},
    "unevaluatedItems": {"type": "array", "unevaluatedItems": False},
    "unknown keyword": {"type": "integer", "frobnicate": 3},
    "format idn-email": {"type": "string", "format": "idn-email"},
    "format regex": {"type": "string", "format": "regex"},
    "made-up format": {"type": "string", "format": "not-a-format"},
    "remote $ref": {"$ref": "https://example.com/schema.json"},
    "required key not in properties": {"type": "object", "required": ["z"]},
    "nested in items": {"type": "array", "items": {"not": {"type": "string"}}},
    "nested in properties": {"type": "object", "properties": {"a": {"uniqueItems": True}}},
    "nested in anyOf": {"anyOf": [{"type": "string", "format": "regex"}]},
    "nested in $defs": {"$defs": {"x": {"if": {}}}, "$ref": "#/$defs/x"},
}


@pytest.mark.parametrize("name", list(UNSUPPORTED))
def test_unenforceable_schema_is_refused(cache, name):
    with pytest.raises(SchemaError):
        cache.get(schema_format(UNSUPPORTED[name]))


def test_xgrammar_still_leaks_control_bytes_into_length_bounded_strings(cache):
    """Why the UTF-8 guard bans bytes below 0x20 (and so why minLength/maxLength can be
    supported). If an xgrammar upgrade fixes this, this test fails: note it, and keep the
    ban anyway, since compact JSON never needs such a byte raw."""
    compiled = cache.compiler.compile_json_schema(
        '{"type":"string","maxLength":6}', any_whitespace=False)
    leaked = [b for b in range(0x20) if cache.matcher(compiled).accept_string('"a' + chr(b))]
    assert 0x19 in leaked and 0x00 in leaked
    plain = cache.compiler.compile_json_schema('{"type":"string"}', any_whitespace=False)
    assert not [b for b in range(0x20) if cache.matcher(plain).accept_string('"a' + chr(b))]


def test_annotations_are_allowed(cache):
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "T",
              "description": "d", "type": "integer", "default": 1, "examples": [1]}
    assert accepts(cache, schema, "1")


def test_schema_nesting_is_capped():
    schema = {"type": "integer"}
    for _ in range(40):
        schema = {"type": "array", "items": schema}
    with pytest.raises(SchemaError, match="deeper"):
        check_schema(schema)


def test_schema_size_is_capped(tokenizer):
    small = GrammarCache(tokenizer, MODEL_VOCAB, max_schema_bytes=200)
    big = {"type": "object", "properties": {f"p{i}": {"type": "integer"} for i in range(40)}}
    with pytest.raises(SchemaError, match="limit is 200"):
        small.get(schema_format(big))
    assert small.misses == 0  # refused before any compile


@pytest.mark.parametrize("fmt", [
    {"type": "xml"},
    {"type": "json_schema"},
    {"type": "json_schema", "json_schema": {"name": "x"}},
    {"type": "json_schema", "json_schema": {"schema": "{not json"}},
    {"type": "json_schema", "json_schema": {"schema": {"type": "banana"}}},
    "json_object",
])
def test_malformed_response_format_is_refused(cache, fmt):
    with pytest.raises(SchemaError):
        cache.get(fmt)


def test_text_format_means_unconstrained(cache):
    assert parse_response_format(None, 100) is None
    assert cache.get({"type": "text"}) is None


def test_json_object_accepts_any_object(cache):
    matcher = cache.matcher(cache.get({"type": "json_object"}))
    assert matcher.accept_string('{"a": [1, {"b": null}], "c": "x"}') and matcher.is_completed()
    assert not cache.matcher(cache.get({"type": "json_object"})).accept_string("[1]")


# --------------------------------------------------------------- cache keys and LRU


def test_dict_and_string_schemas_share_one_key():
    as_dict = {"type": "object", "properties": {"b": {"type": "integer"}, "a": {}}}
    as_text = '{ "type" : "object",\n  "properties": {"b": {"type":"integer"}, "a": {}} }'
    assert schema_key(as_dict) == schema_key(as_text)
    assert schema_key(as_text) == '{"type":"object","properties":{"b":{"type":"integer"},"a":{}}}'


def test_property_order_gives_separate_entries(tokenizer):
    cache = GrammarCache(tokenizer, MODEL_VOCAB)
    ab = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
          "required": ["a", "b"]}
    ba = {"type": "object", "properties": {"b": {"type": "integer"}, "a": {"type": "integer"}},
          "required": ["a", "b"]}
    assert schema_key(ab) != schema_key(ba)
    first, second = cache.get(schema_format(ab)), cache.get(schema_format(ba))
    assert (cache.misses, cache.hits, len(cache)) == (2, 0, 2)
    # And the order matters to the output: each grammar emits its own order only.
    assert cache.matcher(first).accept_string('{"a": 1, "b": 2}')
    assert not cache.matcher(second).accept_string('{"a": 1, "b": 2}')
    # Same schema with other whitespace, as a string: a hit, not a third entry.
    cache.get(schema_format(json.dumps(ab, indent=4)))
    assert (cache.misses, cache.hits, len(cache)) == (2, 1, 2)


def test_whitespace_inside_strings_is_kept():
    assert schema_key('{"description": "two  spaces"}') == '{"description":"two  spaces"}'


def test_cache_is_lru_and_bounded(tokenizer):
    cache = GrammarCache(tokenizer, MODEL_VOCAB, max_entries=2)
    a, b, c = ({"type": "integer", "maximum": n} for n in (1, 2, 3))
    cache.get(schema_format(a))
    cache.get(schema_format(b))
    cache.get(schema_format(a))  # a is now the most recent
    cache.get(schema_format(c))  # evicts b
    assert (cache.hits, cache.misses, cache.evictions, len(cache)) == (1, 3, 1, 2)
    cache.get(schema_format(a))
    assert cache.hits == 2
    cache.get(schema_format(b))
    assert cache.misses == 4


def test_compile_hook_sees_misses_only(tokenizer):
    cache = GrammarCache(tokenizer, MODEL_VOCAB)
    seen = []
    cache.on_compile = seen.append
    cache.get(schema_format({"type": "boolean"}))
    cache.get(schema_format({"type": "boolean"}))
    assert len(seen) == 1 and seen[0] > 0


# --------------------------------------------------------------- vocab, stop tokens, masks


def allowed_ids(row: torch.Tensor, vocab: int) -> list[int]:
    return [i for i in range(vocab) if (int(row[i // 32]) >> (i % 32)) & 1]


def test_tokenizer_info_uses_the_models_vocab_size(cache, tokenizer):
    assert cache.tokenizer_info.vocab_size == MODEL_VOCAB != len(tokenizer)
    masker = TokenMasker(MODEL_VOCAB, 2, torch.device("cpu"))
    assert masker.words * 32 >= MODEL_VOCAB > (masker.words - 1) * 32
    matcher = cache.matcher(cache.get(schema_format({"type": "string"})))
    masker.fill(0, matcher)
    allowed = allowed_ids(masker.buffer[0], MODEL_VOCAB)
    assert allowed and all(i < len(tokenizer) for i in allowed), "a padding id was allowed"


def test_stop_tokens_include_im_end(cache, tokenizer):
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert im_end in cache.stop_token_ids
    assert cache.tokenizer_info.stop_token_ids == cache.stop_token_ids
    matcher = cache.matcher(cache.get(schema_format({"enum": ["red"]})))
    assert matcher.accept_string('"red"')
    masker = TokenMasker(MODEL_VOCAB, 1, torch.device("cpu"))
    masker.fill(0, matcher)
    # The grammar is complete: the only token it lets through is the stop token.
    assert allowed_ids(masker.buffer[0], MODEL_VOCAB) == [im_end]
    assert matcher.accept_token(im_end) and matcher.is_terminated()


class _NoMaskNeeded:
    """A matcher that reports "nothing to mask" without writing its row."""

    def fill_next_token_bitmask(self, bitmask, index):
        return False


class _AllowsNothing:
    def fill_next_token_bitmask(self, bitmask, index):
        bitmask[index].zero_()
        return True


def test_no_mask_needed_row_is_set_to_all_allowed():
    masker = TokenMasker(MODEL_VOCAB, 2, torch.device("cpu"))
    masker.buffer.fill_(0x0F0F0F0F)  # left over from another request's step
    masker.fill(1, _NoMaskNeeded())
    assert bool((masker.buffer[1] == -1).all())
    assert bool((masker.buffer[0] == 0x0F0F0F0F).all())  # other rows untouched
    logits = torch.zeros(2, MODEL_VOCAB)
    out = apply_token_mask(logits, torch.tensor([1]), masker.rows(2)[1:])
    assert bool(torch.isfinite(out[1]).all())


def test_a_mask_that_allows_nothing_raises():
    masker = TokenMasker(MODEL_VOCAB, 1, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="allows no next token"):
        masker.fill(0, _AllowsNothing())


def test_masker_grows_past_max_rows(cache):
    masker = TokenMasker(MODEL_VOCAB, 1, torch.device("cpu"))
    matcher = cache.matcher(cache.get(schema_format({"type": "boolean"})))
    masker.fill(3, matcher)
    assert masker.buffer.shape[0] == 4


def test_apply_mask_matches_xgrammar():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(5, MODEL_VOCAB, generator=g)
    bitmask = torch.randint(-(2**31), 2**31 - 1, (3, -(-MODEL_VOCAB // 32)), generator=g,
                            dtype=torch.int64).to(torch.int32)
    rows = torch.tensor([0, 2, 4])
    ours = apply_token_mask(logits, rows, bitmask)
    theirs = logits.clone()
    # xgrammar indexes its bitmask by logits row; ours has one row per constrained request.
    full = torch.full((5, bitmask.shape[1]), -1, dtype=torch.int32)
    full[rows] = bitmask
    xgr.apply_token_bitmask_inplace(theirs, full, indices=rows.tolist(), backend="cpu")
    assert torch.equal(ours, theirs)
    assert torch.equal(ours[[1, 3]], logits[[1, 3]])  # unconstrained rows untouched


def _reference_apply(logits, rows, bitmask):
    """The first implementation (shift and AND over int32), kept as the reference."""
    vocab = logits.shape[-1]
    shifts = torch.arange(32, device=logits.device, dtype=torch.int32)
    bits = ((bitmask.unsqueeze(-1) >> shifts) & 1).bool().reshape(bitmask.shape[0], -1)
    allowed = torch.zeros(bitmask.shape[0], vocab, dtype=torch.bool, device=logits.device)
    width = min(vocab, bits.shape[1])
    allowed[:, :width] = bits[:, :width]
    masked = logits.index_select(0, rows).masked_fill(~allowed, float("-inf"))
    return logits.index_put((rows,), masked)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("vocab,words", [(MODEL_VOCAB, -(-MODEL_VOCAB // 32)), (151936, 4748),
                                         (100, 2), (70, 3)])  # 70: bitmask wider than vocab
@pytest.mark.parametrize("rows", [None, [1], [0, 2, 3], [3, 0]])
def test_apply_mask_is_exactly_the_reference(device, vocab, words, rows):
    g = torch.Generator().manual_seed(vocab + len(rows or []))
    n = 4
    logits = torch.randn(n, vocab, generator=g).to(device)
    k = n if rows is None else len(rows)
    bitmask = torch.randint(-(2**31), 2**31 - 1, (k, words), generator=g,
                            dtype=torch.int64).to(torch.int32)
    bitmask[0] = -1  # all allowed
    if k > 1:
        bitmask[1] = 0  # all disallowed
    bitmask = bitmask.to(device)
    index = None if rows is None else torch.tensor(rows, device=device)
    ref_rows = torch.arange(n, device=device) if rows is None else index
    ours = apply_token_mask(logits, index, bitmask)
    assert torch.equal(ours, _reference_apply(logits, ref_rows, bitmask))
    if words * 32 < vocab:  # constrained rows only: the others are untouched
        assert bool(torch.isinf(ours[ref_rows, words * 32:]).all())


def test_apply_mask_treats_ids_past_the_bitmask_as_disallowed():
    logits = torch.zeros(1, 40)
    out = apply_token_mask(logits, None, torch.full((1, 1), -1, dtype=torch.int32))
    assert bool(torch.isfinite(out[0, :32]).all()) and bool(torch.isinf(out[0, 32:]).all())


def test_sampler_skips_gather_when_every_row_is_constrained(monkeypatch):
    from mini_vllm import sampler as sampler_mod

    seen = []
    real = sampler_mod.apply_token_mask

    def spy(logits, rows, bitmask):
        seen.append(None if rows is None else rows.tolist())
        return real(logits, rows, bitmask)

    monkeypatch.setattr(sampler_mod, "apply_token_mask", spy)
    logits = torch.randn(3, MODEL_VOCAB)
    full = torch.full((3, -(-MODEL_VOCAB // 32)), -1, dtype=torch.int32)
    Sampler()(logits, [SamplingParams()] * 3, token_mask=([0, 1, 2], full))
    Sampler()(logits, [SamplingParams()] * 3, token_mask=([0, 2], full[:2]))
    assert seen == [None, [0, 2]]


# --------------------------------------------------------------- sampler order


def one_hot_mask(allowed: list[int], vocab=MODEL_VOCAB) -> torch.Tensor:
    mask = torch.zeros(1, -(-vocab // 32), dtype=torch.int64)
    for i in allowed:
        mask[0, i // 32] |= 1 << (i % 32)
    return torch.where(mask >= 2**31, mask - 2**32, mask).to(torch.int32)


@pytest.mark.parametrize("params", [
    SamplingParams(),                                  # greedy fast path
    SamplingParams(temperature=1.0, top_k=1),          # top-k keeps only the best
    SamplingParams(temperature=0.7, top_p=0.01),       # top-p keeps only the best
    SamplingParams(temperature=1.0, top_k=1, seed=3),  # seeded row
])
def test_mask_is_applied_before_every_filter(params):
    logits = torch.zeros(1, MODEL_VOCAB)
    logits[0, 7] = 50.0  # the overwhelming favourite, but not allowed
    logits[0, 11] = 1.0
    gens = [torch.Generator().manual_seed(params.seed)] if params.seed is not None else None
    out = Sampler()(logits, [params], gens, token_mask=([0], one_hot_mask([11, 12])))
    assert out.tolist() == [11]


def test_every_sample_is_allowed_at_temperature_one():
    g = torch.Generator().manual_seed(1)
    sampler = Sampler()
    for _ in range(200):
        logits = torch.randn(3, MODEL_VOCAB, generator=g) * 3
        allowed = torch.randperm(MODEL_VOCAB, generator=g)[:5].tolist()
        params = [SamplingParams(temperature=1.0), SamplingParams(temperature=1.0, top_p=0.9),
                  SamplingParams(temperature=1.0)]
        out = sampler(logits, params, token_mask=([1], one_hot_mask(allowed)))
        assert out[1].item() in allowed


# --------------------------------------------------------------- engine end to end


SCHEMAS = {
    "object": {"type": "object", "properties": {
        "color": {"enum": ["red", "green", "blue"]},
        "count": {"type": "integer", "minimum": 0, "maximum": 99},
        "ok": {"type": "boolean"}}, "required": ["color", "count", "ok"]},
    "array": {"type": "array", "items": {"enum": ["a", "bb", "ccc"]}, "minItems": 1,
              "maxItems": 3},
    "string": {"type": "object", "properties": {"name": {"type": "string", "pattern": "^.{0,6}$"}},
               "required": ["name"]},
}


def valid(name, value) -> bool:
    if name == "object":
        return (set(value) == {"color", "count", "ok"} and value["color"] in ("red", "green", "blue")
                and type(value["count"]) is int and 0 <= value["count"] <= 99
                and type(value["ok"]) is bool)
    if name == "array":
        return isinstance(value, list) and 1 <= len(value) <= 3 and all(
            v in ("a", "bb", "ccc") for v in value)
    return set(value) == {"name"} and isinstance(value["name"], str) and len(value["name"]) <= 6


@pytest.mark.parametrize("name", list(SCHEMAS))
def test_outputs_parse_and_match_the_schema(engine, tokenizer, name):
    requests = [
        (f"{name}{seed}", [5, 6, 7], SamplingParams(temperature=1.0, seed=seed, max_tokens=200),
         schema_format(SCHEMAS[name]))
        for seed in range(6)
    ]
    for rid, out in run(engine, requests).items():
        assert out.finish_reason == "stop", (rid, out.token_ids)
        assert out.token_ids[-1] in engine.grammars.stop_token_ids
        value = json.loads(text_of(tokenizer, out))
        assert valid(name, value), (rid, value)


def test_grammar_ends_the_request_even_with_ignore_eos(engine, tokenizer):
    params = SamplingParams(max_tokens=200, stop_token_ids=[])  # what ignore_eos sends
    out = run(engine, [("r", [1, 2], params, schema_format(SCHEMAS["object"]))])["r"]
    assert out.finish_reason == "stop" and len(out.token_ids) < 200
    assert valid("object", json.loads(text_of(tokenizer, out)))


def test_max_tokens_cuts_the_json_with_length(engine, tokenizer):
    params = SamplingParams(max_tokens=3)
    out = run(engine, [("r", [1, 2], params, schema_format(SCHEMAS["object"]))])["r"]
    assert out.finish_reason == "length" and len(out.token_ids) == 3


def test_unconstrained_requests_are_unchanged_in_a_mixed_batch(model_path, tokenizer):
    plain = [(f"p{i}", [3 + i, 9, 4], SamplingParams(max_tokens=12), None) for i in range(3)]
    alone = run(make_engine(model_path, tokenizer), plain)
    constrained = [(f"c{i}", [8, i + 1], SamplingParams(temperature=1.0, seed=i, max_tokens=200),
                    schema_format(SCHEMAS["object"])) for i in range(3)]
    mixed = run(make_engine(model_path, tokenizer), constrained + plain)
    for rid, _, _, _ in plain:
        assert mixed[rid].token_ids == alone[rid].token_ids
    for rid, _, _, _ in constrained:
        assert valid("object", json.loads(text_of(tokenizer, mixed[rid])))


class _AllowAll:
    """A matcher whose mask allows every id: the mask path runs and must change nothing.

    (xgrammar has no truly permissive grammar for a byte-level vocab: a lone byte that
    is not valid UTF-8 never matches a character class, so it would be masked.)"""

    def fill_next_token_bitmask(self, bitmask, index):
        bitmask[index].fill_(-1)
        return True

    def accept_token(self, token_id):
        return True

    def is_terminated(self):
        return False


def test_an_all_allowing_mask_gives_unconstrained_greedy_output(model_path, tokenizer):
    params = SamplingParams(max_tokens=40, stop_token_ids=[])
    free = run(make_engine(model_path, tokenizer), [("r", [4, 9, 2], params, None)])["r"]
    engine = make_engine(model_path, tokenizer)
    engine.add_request("r", [4, 9, 2], SamplingParams(max_tokens=40, stop_token_ids=[]))
    engine.scheduler.waiting[-1].grammar = _AllowAll()
    masked = run(engine, [])["r"]
    assert masked.token_ids == free.token_ids
    # Padding ids were open to the free run too, and it never chose one here; the real
    # grammars above mask them (test_tokenizer_info_uses_the_models_vocab_size).


def test_preemption_mid_generation_keeps_the_grammar_state(model_path, tokenizer):
    def generate(preempt_at):
        engine = make_engine(model_path, tokenizer)
        fmt = schema_format(SCHEMAS["string"])
        engine.add_request("r", [5, 5], SamplingParams(max_tokens=60),
                           grammar=engine.grammars.get(fmt))
        steps, out = 0, None
        while engine.has_unfinished_requests():
            for o in engine.step():
                out = o
            steps += 1
            if steps == preempt_at:
                engine.scheduler._preempt(engine.scheduler.running.pop())
        return out, engine.scheduler.num_preemptions

    reference, _ = generate(None)
    preempted, count = generate(4)
    assert count == 1
    assert preempted.token_ids == reference.token_ids and preempted.finish_reason == "stop"
    assert valid("string", json.loads(text_of(tokenizer, preempted)))


# --------------------------------------------------------------- UTF-8 guard


# Second bytes at every edge of the lead-specific ranges (80-8F, 90-9F, A0-BF).
_TAIL_STARTS = (0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF)


def utf8_verdict(seq: bytes) -> str:
    """The reference: Python's strict UTF-8 codec, plus the control-byte ban.

    "partial" if some continuation completes it: Python's incremental decoder can't
    say, as it holds back ED A0 rather than rejecting it.
    """
    if any(b < 0x20 for b in seq):
        return "invalid"
    if strict_utf8(seq):
        return "complete"
    for n in (1, 2, 3):
        for first in _TAIL_STARTS:
            if strict_utf8(seq + bytes([first]) + b"\x80" * (n - 1)):
                return "partial"
    return "invalid"


def strict_utf8(seq: bytes) -> bool:
    try:
        seq.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def strict_utf8_prefix(seq: bytes) -> bool:
    """Valid UTF-8, apart from at most one unfinished character at the end."""
    return utf8_verdict(seq) != "invalid"


def walk(guard: Utf8Guard, token_ids, state=UTF8_START) -> int:
    for t in token_ids:
        state = guard.advance(state, t)
        if state == UTF8_REJECT:
            break
    return state


BYTES = [bytes([b]) for b in range(256)]
SINGLE = Utf8Guard(BYTES, 256, [])  # one token per byte

# Each class of invalid UTF-8, as bytes; the last one is where it breaks.
INVALID = {
    "stray continuation byte": b"\x80",
    "stray continuation byte (BF)": b"\xbf",
    "overlong 2-byte lead C0": b"\xc0",
    "overlong 2-byte lead C1": b"\xc1",
    "overlong 3-byte (E0 80-9F)": b"\xe0\x9f",
    "surrogate (ED A0-BF)": b"\xed\xa0",
    "surrogate, last (ED BF BF)": b"\xed\xbf",
    "overlong 4-byte (F0 80-8F)": b"\xf0\x8f",
    "above U+10FFFF (F4 90-BF)": b"\xf4\x90",
    "above U+10FFFF lead F5": b"\xf5",
    "invalid lead F8": b"\xf8",
    "invalid lead FF": b"\xff",
    "ASCII where a continuation is due": b"\xc3\x41",
    "new lead where a continuation is due": b"\xe1\x80\xc3",
    "short 4-byte character": b"\xf1\x80\x80\x41",
    "NUL": b"\x00",
    "control 0x19": b"\x19",
    "raw tab": b"\t",
    "raw newline": b"\n",
    "raw carriage return": b"\r",
}
VALID = {
    "printable ASCII": b" ~\x7f",
    "U+0080": b"\xc2\x80",
    "U+07FF": b"\xdf\xbf",
    "U+0800 (E0 A0)": b"\xe0\xa0\x80",
    "U+D7FF, below the surrogates (ED 9F)": b"\xed\x9f\xbf",
    "U+E000, above the surrogates": b"\xee\x80\x80",
    "U+FFFF": b"\xef\xbf\xbf",
    "U+10000 (F0 90)": b"\xf0\x90\x80\x80",
    "U+10FFFF (F4 8F)": b"\xf4\x8f\xbf\xbf",
    "U+40000 (F1)": b"\xf1\x80\x80\x80",
}


@pytest.mark.parametrize("name", list(INVALID))
def test_guard_rejects_each_invalid_byte_class(name):
    seq = INVALID[name]
    *before, last = seq
    state = walk(SINGLE, before)
    assert state != UTF8_REJECT, f"{name}: rejected before its last byte"
    assert SINGLE.advance(state, last) == UTF8_REJECT
    # The mask says the same: the breaking byte is not allowed from that state.
    assert last not in allowed_ids(SINGLE.masks[state], 256)


@pytest.mark.parametrize("name", list(VALID))
def test_guard_accepts_valid_characters(name):
    seq = VALID[name]
    state = UTF8_START
    for b in seq:
        assert b in allowed_ids(SINGLE.masks[state], 256), f"{name}: byte {b:#x} masked"
        state = SINGLE.advance(state, b)
    assert state == UTF8_START


# A prefix reaching each state, to check transitions from inside a character.
STATE_PREFIX = {
    UTF8_START: b"", UTF8_NEED1: b"\xc3", UTF8_NEED2: b"\xe1", UTF8_NEED3: b"\xf1",
    UTF8_AFTER_E0: b"\xe0", UTF8_AFTER_ED: b"\xed", UTF8_AFTER_F0: b"\xf0",
    UTF8_AFTER_F4: b"\xf4",
}


def test_guard_matches_pythons_strict_codec_on_every_two_byte_token():
    """Every 1- and 2-byte token, from every state, against Python's UTF-8 decoder."""
    tokens = BYTES + [bytes([a, b]) for a in range(256) for b in range(256)]
    guard = Utf8Guard(tokens, len(tokens), [])
    for state, prefix in STATE_PREFIX.items():
        assert walk(SINGLE, prefix) == state
        got = guard.trans[state].tolist()
        for t, tok in enumerate(tokens):
            verdict = utf8_verdict(prefix + tok)
            if verdict == "invalid":
                assert got[t] == UTF8_REJECT, (prefix, tok)
            else:
                assert got[t] != UTF8_REJECT, (prefix, tok)
                assert (got[t] == UTF8_START) == (verdict == "complete"), (prefix, tok)


def test_guard_matches_pythons_strict_codec_on_three_and_four_byte_tokens():
    edges = [0x00, 0x41, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC3, 0xFF]
    tokens = [bytes([a, b, c]) for a in range(0xC0, 0x100) for b in range(256) for c in edges]
    tokens += [bytes([a, b, c, d]) for a in range(0xF0, 0xF8) for b in range(0x70, 0xC8)
               for c in (0x80, 0xBF, 0x41) for d in (0x80, 0xBF, 0x41, 0xC3)]
    guard = Utf8Guard(tokens, len(tokens), [])
    got = guard.trans[UTF8_START].tolist()
    for t, tok in enumerate(tokens):
        verdict = utf8_verdict(tok)
        assert (got[t] == UTF8_REJECT) == (verdict == "invalid"), tok
        if verdict != "invalid":
            assert (got[t] == UTF8_START) == (verdict == "complete"), tok


def test_a_token_can_split_a_character_and_the_stop_token_waits_for_its_end():
    # "€" is E2 82 AC. Token 4 ends mid-character, 5 finishes it; 1 then 3 likewise.
    tokens = [b'"', b"\xe2\x82", b"\xac", b'\xac"', b"a\xe2", b"\x82\xac", b"<stop>"]
    stop = 6
    guard = Utf8Guard(tokens, len(tokens), [stop])
    assert guard.advance(UTF8_START, 4) == UTF8_NEED2
    assert walk(guard, [4, 5]) == UTF8_START
    assert walk(guard, [1]) == UTF8_NEED1
    assert walk(guard, [1, 3]) == UTF8_START
    assert walk(guard, [1, 2, 0]) == UTF8_START
    # Mid-character: only a continuation fits; not '"', not a new lead, not the stop.
    assert allowed_ids(guard.masks[UTF8_NEED1], len(tokens)) == [2, 3]
    assert allowed_ids(guard.masks[UTF8_NEED2], len(tokens)) == [2, 5]  # AC, then one more
    assert guard.advance(UTF8_NEED1, stop) == UTF8_REJECT
    assert guard.advance(UTF8_START, stop) == UTF8_START
    # A token that does not continue the character is rejected even if it is valid alone.
    assert guard.advance(UTF8_NEED1, 0) == UTF8_REJECT and guard.advance(UTF8_START, 0) == 0


def test_guard_masks_padding_and_dropped_special_tokens(tokenizer):
    import copy

    tok = copy.deepcopy(tokenizer)
    tok.add_special_tokens({"additional_special_tokens": ["<|im_start|>"]})
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    assert dropped_token_ids(tok, [im_end]) == [im_start]
    assert tok.decode([im_start], skip_special_tokens=True) == ""
    cache = GrammarCache(tok, MODEL_VOCAB)
    allowed = allowed_ids(cache.utf8.masks[UTF8_START], MODEL_VOCAB)
    assert im_start not in allowed and im_end in allowed
    assert max(allowed) < len(tok), "a padding id was allowed"
    # xgrammar itself would let <|im_start|> into a string: its text is valid there.
    matcher = cache.matcher(cache.get(schema_format({"type": "string"})))
    assert matcher.accept_string('"a')
    masker = TokenMasker(MODEL_VOCAB, 1, torch.device("cpu"))
    masker.fill(0, matcher)
    assert im_start in allowed_ids(masker.buffer[0], MODEL_VOCAB)


def test_compact_json_never_needs_a_control_byte_outside_strings(cache):
    """Why the guard can ban bytes below 0x20: with fixed separators the grammar accepts
    none between tokens, and every valid document has a compact form without one."""
    doc = {"a": [1, 2.5, -3e2, True, False, None, "x\ny\u0001\"\\"], "b": {"c": {}, "d": []},
           "é😀": "ü"}
    text = json.dumps(doc, ensure_ascii=False, separators=(", ", ": "))
    assert not any(b < 0x20 for b in text.encode())
    compiled = cache.get({"type": "json_object"})
    matcher = cache.matcher(compiled)
    assert matcher.accept_string(text) and matcher.is_completed()
    in_string = escaped = False
    for i, ch in enumerate(text + " "):
        if not in_string:
            for b in range(0x20):
                m = cache.matcher(compiled)
                assert not (m.accept_string(text[:i]) and m.accept_string(chr(b))), (i, b)
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True


def byte_token(cache, b: int) -> int:
    return cache.tokenizer_info.decoded_vocab.index(bytes([b]))


# What xgrammar 0.2.9 lets through by itself, inside a string after '"a'.
LEAKS = {
    "surrogate in a plain string": ({"type": "string"}, b"\xed\xa0"),
    "surrogate in json_object": (None, b"\xed\xa0"),
    "overlong 4-byte in a pattern": ({"type": "string", "pattern": "^.{0,6}$"}, b"\xf0\x84"),
    "control byte with maxLength": ({"type": "string", "maxLength": 6}, b"\x19"),
    "NUL with minLength": ({"type": "string", "minLength": 1}, b"\x00"),
    "control byte in a length-bounded key": (
        {"type": "object", "propertyNames": {"maxLength": 4}, "minProperties": 1}, b"\x01"),
}


@pytest.mark.parametrize("name", list(LEAKS))
def test_guard_closes_what_xgrammar_leaks(cache, name):
    schema, seq = LEAKS[name]
    fmt = {"type": "json_object"} if schema is None else schema_format(schema)
    matcher = cache.matcher(cache.get(fmt))
    assert matcher.accept_string('{"a' if schema is None or "propertyNames" in schema else '"a')
    masker = TokenMasker(MODEL_VOCAB, 2, torch.device("cpu"))
    state = UTF8_START
    *before, last = seq
    for b in before:
        t = byte_token(cache, b)
        masker.fill(0, matcher, cache.utf8.masks[state])
        assert t in allowed_ids(masker.buffer[0], MODEL_VOCAB)
        assert matcher.accept_token(t)
        state = cache.utf8.advance(state, t)
    t = byte_token(cache, last)
    masker.fill(0, matcher)  # xgrammar alone
    assert t in allowed_ids(masker.buffer[0], MODEL_VOCAB), "xgrammar no longer leaks this"
    masker.fill(1, matcher, cache.utf8.masks[state])  # with the guard
    assert t not in allowed_ids(masker.buffer[1], MODEL_VOCAB)
    assert allowed_ids(masker.buffer[1], MODEL_VOCAB), "the guard left nothing allowed"


LENGTH_SCHEMAS = {
    "minLength/maxLength": (
        {"type": "object", "properties": {"name": {"type": "string", "minLength": 2,
                                                   "maxLength": 6}}, "required": ["name"]},
        lambda v: set(v) == {"name"} and isinstance(v["name"], str) and 2 <= len(v["name"]) <= 6),
    "propertyNames lengths": (
        {"type": "object", "propertyNames": {"minLength": 2, "maxLength": 4},
         "additionalProperties": {"type": "integer"}, "minProperties": 1, "maxProperties": 2},
        lambda v: 1 <= len(v) <= 2 and all(2 <= len(k) <= 4 for k in v)
        and all(type(x) is int for x in v.values())),
    "plain string": (
        {"type": "object", "properties": {"s": {"type": "string"}}, "required": ["s"]},
        lambda v: set(v) == {"s"} and isinstance(v["s"], str)),
}


@pytest.mark.parametrize("name", list(LENGTH_SCHEMAS))
def test_strings_are_strict_utf8_valid_json_and_in_bounds(engine, tokenizer, name):
    schema, check = LENGTH_SCHEMAS[name]
    requests = [(f"r{seed}", [5, 6, 7], SamplingParams(temperature=1.0, seed=seed, max_tokens=200),
                 schema_format(schema)) for seed in range(24)]
    vocab = engine.grammars.tokenizer_info.decoded_vocab
    outputs = run(engine, requests)
    for rid, out in outputs.items():
        if out.finish_reason == "length" and name == "plain string":
            # An unbounded string can run to max_tokens: what there is must still be
            # strict UTF-8, without control bytes.
            raw = b"".join(vocab[t] for t in out.token_ids)
            assert strict_utf8_prefix(raw), (rid, raw)
            continue
        assert out.finish_reason == "stop", (rid, out.token_ids)
        raw = b"".join(vocab[t] for t in out.token_ids[:-1])
        text = raw.decode("utf-8")  # strict: raises on surrogates, overlongs, ...
        assert text == text_of(tokenizer, out)
        value = json.loads(text)  # strict: raises on a raw control character
        assert check(value), (rid, value)


def test_preemption_mid_character_keeps_the_utf8_state(model_path, tokenizer):
    fmt = schema_format(LENGTH_SCHEMAS["plain string"][0])
    params = SamplingParams(temperature=1.0, seed=3, max_tokens=120)

    def generate(preempt):
        engine = make_engine(model_path, tokenizer)
        engine.add_request("r", [5, 5], params, grammar=engine.grammars.get(fmt))
        request, out, preempted_in = engine.scheduler.waiting[-1], None, None
        while engine.has_unfinished_requests():
            for o in engine.step():
                out = o
            if preempt and preempted_in is None and request.utf8_state not in (None, UTF8_START):
                preempted_in = request.utf8_state
                engine.scheduler._preempt(engine.scheduler.running.pop())
                assert request.utf8_state == preempted_in
        return out, preempted_in, engine.scheduler.num_preemptions

    reference, _, _ = generate(False)
    out, state, count = generate(True)
    assert count == 1 and state is not None, "never mid-character: pick another seed"
    assert out.token_ids == reference.token_ids and out.finish_reason == "stop"
    json.loads(text_of(tokenizer, out))


def test_a_utf8_violation_fails_only_its_request(model_path, tokenizer):
    """If a token got past the mask anyway, accept-time checking still catches it."""
    engine = make_engine(model_path, tokenizer)
    fmt = schema_format(SCHEMAS["object"])
    engine.add_request("bad", [8, 2], SamplingParams(max_tokens=50), grammar=engine.grammars.get(fmt))
    engine.add_request("ok", [8, 3], SamplingParams(max_tokens=50), grammar=engine.grammars.get(fmt))
    bad = engine.scheduler.waiting[0]
    error = engine._advance_grammar(bad, byte_token(engine.grammars, 0x80))
    assert error is not None and "not valid UTF-8" in error
    assert bad.utf8_state == UTF8_START  # unchanged by a rejected token


# --------------------------------------------------------------- failure isolation


class _Wrapped:
    """Delegates to a real matcher, failing one way after ``after`` accepted tokens."""

    def __init__(self, matcher, how, after=2):
        self.matcher, self.how, self.after, self.accepted = matcher, how, after, 0

    def fill_next_token_bitmask(self, bitmask, index):
        if self.accepted >= self.after:
            if self.how == "fill raises":
                raise RuntimeError("boom in fill")
            if self.how == "allows nothing":
                bitmask[index].zero_()
                return True
        return self.matcher.fill_next_token_bitmask(bitmask, index)

    def accept_token(self, token_id):
        if self.accepted >= self.after:
            if self.how == "accept raises":
                raise RuntimeError("boom in accept")
            if self.how == "accept rejects":
                return False
        self.accepted += 1
        return self.matcher.accept_token(token_id)

    def is_terminated(self):
        return self.matcher.is_terminated()


@pytest.mark.parametrize("how", ["fill raises", "allows nothing", "accept raises", "accept rejects"])
def test_a_grammar_failure_fails_only_its_request(model_path, tokenizer, how):
    fmt = schema_format(SCHEMAS["object"])
    others = [("plain", [3, 9, 4], SamplingParams(max_tokens=12), None),
              ("good", [8, 1], SamplingParams(temperature=1.0, seed=1, max_tokens=200), fmt)]
    expected = run(make_engine(model_path, tokenizer), others)

    engine = make_engine(model_path, tokenizer)
    engine.add_request("bad", [8, 2], SamplingParams(temperature=1.0, seed=2, max_tokens=200),
                       grammar=engine.grammars.get(fmt))
    bad = engine.scheduler.waiting[-1]
    bad.grammar = _Wrapped(bad.grammar, how)
    final = run(engine, others)

    assert final["bad"].finish_reason == "error"
    assert "structured output failed" in final["bad"].error
    assert len(final["bad"].token_ids) == 2  # nothing appended at or after the failure
    for rid in ("plain", "good"):
        assert final[rid].token_ids == expected[rid].token_ids
        assert final[rid].finish_reason == expected[rid].finish_reason
    engine.scheduler.prefix_cache.evict(engine.runner.cache.num_blocks)
    assert engine.runner.cache.allocator.num_used == 0


# --------------------------------------------------------------- server


@pytest.fixture
def client(model_path, tokenizer):
    from fastapi.testclient import TestClient

    from mini_vllm.server import build_app

    engine = make_engine(model_path, tokenizer, max_schema_bytes=2000)
    with TestClient(build_app(engine, "tiny", warm_up=False)) as client:
        client.engine = engine
        yield client


def chat(client, fmt=None, **kwargs):
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 120, **kwargs}
    if fmt is not None:
        body["response_format"] = fmt
    return client.post("/v1/chat/completions", json=body)


def content(response) -> str:
    return response.json()["choices"][0]["message"]["content"]


def streamed(response) -> tuple[str, list]:
    text, events = "", []
    for line in response.iter_lines():
        if line.startswith("data: ") and line != "data: [DONE]":
            event = json.loads(line[6:])
            events.append(event)
            for choice in event.get("choices", []):
                text += choice["delta"].get("content", "")
    return text, events


def test_server_returns_schema_valid_json(client):
    r = chat(client, schema_format(SCHEMAS["object"]))
    assert r.status_code == 200
    assert r.json()["choices"][0]["finish_reason"] == "stop"
    assert valid("object", json.loads(content(r)))


def test_server_streams_schema_valid_json(client):
    with client.stream("POST", "/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 120, "stream": True,
        "response_format": schema_format(SCHEMAS["array"]),
    }) as r:
        text, events = streamed(r)
    assert valid("array", json.loads(text))
    assert events[-1]["choices"][0]["finish_reason"] == "stop"


def test_json_object_over_http(client):
    r = chat(client, {"type": "json_object"}, max_tokens=300)
    assert r.status_code == 200
    if r.json()["choices"][0]["finish_reason"] == "stop":
        assert isinstance(json.loads(content(r)), dict)


@pytest.mark.parametrize("fmt,match", [
    (schema_format({"type": "array", "uniqueItems": True}), "uniqueItems"),
    (schema_format({"type": "banana"}), "could not be compiled"),
    (schema_format({"type": "object", "properties": {f"p{i}": {"type": "integer"}
                                                     for i in range(200)}}), "limit is 2000"),
    ({"type": "xml"}, "unsupported response_format type"),
])
def test_bad_response_format_is_a_400(client, fmt, match):
    r = chat(client, fmt)
    assert r.status_code == 400 and match in r.json()["detail"]
    assert 'mini_vllm_requests_rejected_total{reason="response_format"}' in client.get("/metrics").text


def test_missing_xgrammar_is_a_400_with_the_install_hint(client, monkeypatch):
    from mini_vllm import structured

    def missing():
        raise structured.StructuredOutputUnavailable()

    monkeypatch.setattr(structured, "_xgrammar", missing)
    client.engine._grammars = None
    r = chat(client, schema_format({"type": "boolean"}))
    assert r.status_code == 400 and "mini-vllm[structured]" in r.json()["detail"]
    assert chat(client).status_code == 200  # unconstrained requests are unaffected


def test_stop_string_that_cannot_appear_changes_nothing(client):
    fmt = schema_format(SCHEMAS["object"])
    plain = content(chat(client, fmt))
    assert content(chat(client, fmt, stop=["ZZZ"])) == plain


def test_stop_string_inside_the_json_truncates_it_there(client):
    fmt = schema_format(SCHEMAS["object"])
    full = content(chat(client, fmt))
    r = chat(client, fmt, stop=['"count"'])
    assert r.json()["choices"][0]["finish_reason"] == "stop"
    # Documented: the JSON is incomplete when a stop string matches inside it.
    assert content(r) == full[: full.index('"count"')]
    with pytest.raises(json.JSONDecodeError):
        json.loads(content(r))


def test_a_failed_grammar_is_a_500_for_that_request_only(client):
    engine = client.engine
    real = engine.grammars.matcher
    engine.grammars.matcher = lambda compiled: _Wrapped(real(compiled), "accept rejects")
    r = chat(client, schema_format(SCHEMAS["object"]))
    assert r.status_code == 500 and "structured output failed" in r.json()["detail"]
    with client.stream("POST", "/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 50, "stream": True,
        "response_format": schema_format(SCHEMAS["object"]),
    }) as s:
        _, events = streamed(s)
    assert "structured output failed" in events[-1]["error"]["message"]
    engine.grammars.matcher = real
    assert chat(client).status_code == 200
    assert 'mini_vllm_requests_total{finish_reason="error"} 2.0' in client.get("/metrics").text


def test_structured_metrics(client):
    fmt = schema_format(SCHEMAS["array"])
    chat(client, fmt)
    chat(client, fmt)
    text = client.get("/metrics").text
    assert "mini_vllm_grammar_cache_misses_total 1.0" in text
    assert "mini_vllm_grammar_cache_hits_total 1.0" in text
    assert "mini_vllm_grammar_cache_entries 1.0" in text
    assert "mini_vllm_grammar_compile_seconds_count 1.0" in text
    fills = [line for line in text.splitlines()
             if line.startswith("mini_vllm_token_mask_fill_seconds_count")]
    assert fills and float(fills[0].split()[-1]) > 0


def test_warm_up_runs_structured_output_and_empties_the_cache(model_path, tokenizer):
    from fastapi.testclient import TestClient

    from mini_vllm.server import build_app

    engine = make_engine(model_path, tokenizer, num_blocks=64, max_num_seqs=2)
    with TestClient(build_app(engine, "tiny")) as client:
        for _ in range(200):
            ready = client.get("/ready")
            if ready.status_code == 200:
                break
            import time

            time.sleep(0.05)
        assert ready.status_code == 200
        assert ready.json()["warm_up"]["structured_output_seconds"] > 0
        assert len(engine.grammars) == 0 and engine.grammars.misses == 0
