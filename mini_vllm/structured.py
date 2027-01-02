"""Structured output: JSON-constrained decoding with xgrammar.

A request with ``response_format`` carries a grammar matcher. Before each sampling step
the engine asks every constrained request's matcher which tokens may come next, as one
bit per vocab id in an int32 bitmask on the host; the sampler uploads the constrained
rows and sets every disallowed logit to -inf before temperature, top-k, top-p or the
greedy argmax see them. After sampling, the matcher accepts the chosen token, and once
the grammar has terminated the request finishes with ``stop``.

xgrammar is optional (``pip install mini-vllm[structured]``) and imported lazily, so
nothing here costs an unconstrained request anything.

Schemas are checked against the keywords xgrammar was measured to enforce (0.2.9;
``tests/test_structured_output.py`` re-checks each one). xgrammar compiles some other
keywords without enforcing them -- ``uniqueItems``, ``not``, ``if``/``then``,
``dependentRequired``, ``oneOf``'s exclusivity, remote ``$ref`` -- so a schema using one
is refused with a 400 rather than silently ignored.

xgrammar 0.2.9 also accepts some byte sequences that are not valid UTF-8 (surrogates;
overlong forms in pattern strings) and, with ``minLength``/``maxLength``, raw control
characters inside strings. ``Utf8Guard`` closes both: it ANDs every constrained row with
a mask that allows only tokens continuing strict RFC 3629 UTF-8 without a byte below
0x20, tracking each request's position inside a multi-byte character.
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable

import torch

DEFAULT_CACHE_SIZE = 64
# Compile time and memory grow with the schema, and the cache bounds entries only.
DEFAULT_MAX_SCHEMA_BYTES = 32 * 1024
MAX_SCHEMA_DEPTH = 32

# Enforced by xgrammar 0.2.9: a value that breaks the keyword is rejected.
SUPPORTED_KEYWORDS = frozenset({
    "type", "enum", "const",
    "properties", "required", "additionalProperties", "unevaluatedProperties",
    "propertyNames", "minProperties", "maxProperties",
    "pattern", "format", "minLength", "maxLength",
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "items", "prefixItems", "minItems", "maxItems",
    "anyOf", "$ref", "$defs", "definitions",
})
# No effect on which values are valid.
ANNOTATIONS = frozenset({
    "title", "description", "default", "examples", "$schema", "$id", "$comment",
    "deprecated", "readOnly", "writeOnly",
})
SUPPORTED_FORMATS = frozenset({
    "email", "date", "time", "date-time", "duration", "uuid", "ipv4", "ipv6",
    "hostname", "uri", "uri-reference", "json-pointer",
})
# Keywords whose value is a schema, a list of schemas, or a map of name -> schema.
_SCHEMA = ("items", "additionalProperties", "unevaluatedProperties", "propertyNames")
_SCHEMA_LIST = ("prefixItems", "anyOf")
_SCHEMA_MAP = ("properties", "$defs", "definitions")


class SchemaError(ValueError):
    """The request's response_format cannot be enforced; the server answers 400."""


class StructuredOutputUnavailable(SchemaError):
    def __init__(self) -> None:
        super().__init__(
            "response_format needs the optional xgrammar dependency: "
            "pip install 'mini-vllm[structured]'"
        )


def _xgrammar():
    try:
        import xgrammar
    except ImportError as exc:
        raise StructuredOutputUnavailable() from exc
    return xgrammar


def check_schema(schema, path: str = "#", depth: int = 0) -> None:
    """Refuse any keyword xgrammar would not enforce, anywhere in the schema."""
    if depth > MAX_SCHEMA_DEPTH:
        raise SchemaError(f"schema nests deeper than {MAX_SCHEMA_DEPTH} levels at {path}")
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict):
        raise SchemaError(f"schema at {path} must be an object or a boolean")
    for key, value in schema.items():
        if key in ANNOTATIONS:
            continue
        if key not in SUPPORTED_KEYWORDS:
            raise SchemaError(
                f"unsupported JSON Schema keyword {key!r} at {path}: it would not be enforced"
            )
        where = f"{path}/{key}"
        if key == "format" and value not in SUPPORTED_FORMATS:
            raise SchemaError(f"unsupported format {value!r} at {where}: it would not be enforced")
        elif key == "$ref" and not (isinstance(value, str) and value.startswith("#")):
            raise SchemaError(f"only local $ref ('#/...') is supported, got {value!r} at {where}")
        elif key in _SCHEMA:
            check_schema(value, where, depth + 1)
        elif key in _SCHEMA_LIST:
            if not isinstance(value, list):
                raise SchemaError(f"{where} must be a list of schemas")
            for i, sub in enumerate(value):
                check_schema(sub, f"{where}/{i}", depth + 1)
        elif key in _SCHEMA_MAP:
            if not isinstance(value, dict):
                raise SchemaError(f"{where} must map names to schemas")
            for name, sub in value.items():
                check_schema(sub, f"{where}/{name}", depth + 1)
    required = schema.get("required", [])
    if required:
        # xgrammar does not enforce a required key that `properties` does not declare.
        missing = [k for k in required if k not in schema.get("properties", {})]
        if missing:
            raise SchemaError(f"required keys {missing} at {path} are not in its properties")


def schema_key(schema, max_bytes: int = DEFAULT_MAX_SCHEMA_BYTES) -> str:
    """Compact JSON text of a schema: one cache key for a dict and for a string.

    Property order is kept (json.loads builds dicts in document order, and json.dumps
    does not sort), because xgrammar emits properties in schema order: two schemas that
    differ only in order constrain the output differently.
    """
    if isinstance(schema, str):
        try:
            schema = json.loads(schema)
        except json.JSONDecodeError as exc:
            raise SchemaError(f"schema is not valid JSON: {exc}") from exc
    text = json.dumps(schema, separators=(",", ":"), ensure_ascii=False)
    size = len(text.encode())
    if size > max_bytes:
        raise SchemaError(f"schema is {size} bytes compacted; the limit is {max_bytes}")
    return text


def parse_response_format(response_format: dict | None, max_bytes: int):
    """-> None (no constraint), ("json_object", "") or ("json_schema", compact schema)."""
    if not response_format:
        return None
    if not isinstance(response_format, dict):
        raise SchemaError("response_format must be an object")
    kind = response_format.get("type")
    if kind == "text":
        return None
    if kind == "json_object":
        return ("json_object", "")
    if kind == "json_schema":
        spec = response_format.get("json_schema")
        if not isinstance(spec, dict) or "schema" not in spec:
            raise SchemaError("response_format.json_schema.schema is required")
        key = schema_key(spec["schema"], max_bytes)
        check_schema(json.loads(key))
        return ("json_schema", key)
    raise SchemaError(f"unsupported response_format type {kind!r}")


def stop_token_ids_for(tokenizer) -> list[int]:
    """The tokens a finished grammar allows: the chat end token and the EOS token."""
    ids = []
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end != getattr(tokenizer, "unk_token_id", None):
        ids.append(im_end)
    eos = tokenizer.eos_token_id
    for token in eos if isinstance(eos, list) else [eos]:
        if token is not None and token not in ids:
            ids.append(token)
    if not ids:
        raise SchemaError("the tokenizer has neither <|im_end|> nor an EOS token")
    return ids


class GrammarCache:
    """Compiled grammars, least recently used first out, at most ``max_entries``.

    xgrammar's own cache is turned off: it is unbounded by default, and this one is the
    bound. Compiles hold the lock, so two never run at once; they are rare and run on a
    server worker thread, never on the engine loop.
    """

    def __init__(
        self,
        tokenizer,
        vocab_size: int,
        *,
        max_entries: int = DEFAULT_CACHE_SIZE,
        max_schema_bytes: int = DEFAULT_MAX_SCHEMA_BYTES,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        xgr = _xgrammar()
        self.vocab_size = vocab_size
        self.stop_token_ids = stop_token_ids_for(tokenizer)
        # The model's vocab size, not len(tokenizer): the logits are padded past the
        # tokenizer's last id, and those padding ids must be masked too.
        self.tokenizer_info = xgr.TokenizerInfo.from_huggingface(
            tokenizer, vocab_size=vocab_size, stop_token_ids=self.stop_token_ids
        )
        self.compiler = xgr.GrammarCompiler(self.tokenizer_info, cache_enabled=False)
        t0 = time.perf_counter()
        self.utf8 = Utf8Guard(
            self.tokenizer_info.decoded_vocab, vocab_size, self.stop_token_ids,
            banned_ids=dropped_token_ids(tokenizer, self.stop_token_ids),
        )
        self.utf8_build_seconds = time.perf_counter() - t0
        self.max_entries = max_entries
        self.max_schema_bytes = max_schema_bytes
        self._entries: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = self.evictions = 0
        self.on_compile: Callable[[float], None] | None = None

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, response_format: dict | None):
        """The compiled grammar for a response_format, or None for unconstrained."""
        key = parse_response_format(response_format, self.max_schema_bytes)
        if key is None:
            return None
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                self.hits += 1
                return self._entries[key]
            self.misses += 1
            t0 = time.perf_counter()
            compiled = self._compile(*key)
            if self.on_compile is not None:
                self.on_compile(time.perf_counter() - t0)
            self._entries[key] = compiled
            if len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self.evictions += 1
            return compiled

    def _compile(self, kind: str, schema: str):
        try:
            # any_whitespace=False: fixed separators. With free whitespace, small models
            # can emit newlines inside JSON until max_tokens.
            if kind == "json_object":
                # strict_mode=False, or {"type": "object"} would allow only {}.
                return self.compiler.compile_json_schema(
                    '{"type":"object"}', any_whitespace=False, strict_mode=False
                )
            return self.compiler.compile_json_schema(schema, any_whitespace=False)
        except RuntimeError as exc:  # xgrammar reports bad schemas as RuntimeError
            raise SchemaError(f"schema could not be compiled: {exc}") from exc

    def matcher(self, compiled):
        return _xgrammar().GrammarMatcher(compiled)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = self.misses = self.evictions = 0


class TokenMasker:
    """Fills one bitmask row per constrained request in a reused host buffer.

    The buffer is pinned on CUDA so the sampler's upload can be asynchronous. Reusing it
    is safe because every step ends with the sampled ids copied to the host, which waits
    for that upload; overlapping steps (no such wait) would need two buffers.
    """

    def __init__(self, vocab_size: int, max_rows: int, device: torch.device) -> None:
        self.vocab_size = vocab_size
        self.words = -(-vocab_size // 32)
        pin = device.type == "cuda"
        self.buffer = torch.zeros(max_rows, self.words, dtype=torch.int32, pin_memory=pin)
        # Bits for real vocab ids only, to tell "allows nothing" from padding bits.
        valid = torch.full((self.words,), -1, dtype=torch.int32)
        tail = vocab_size % 32
        if tail:
            valid[-1] = (1 << tail) - 1
        self.valid = valid

    def fill(self, row: int, matcher, also: torch.Tensor | None = None) -> None:
        """Write the next-token mask of ``matcher`` into buffer row ``row``, AND-ed with
        ``also`` (a packed row, e.g. the UTF-8 guard's) if given.

        Raises if the matcher fails or the result allows no token at all.
        """
        if row >= self.buffer.shape[0]:
            self._grow(row + 1)
        need_apply = matcher.fill_next_token_bitmask(self.buffer, row)
        if not need_apply:
            # "Nothing to mask": do not trust the row to have been written, or a reused
            # buffer would apply some other request's mask from an earlier step.
            self.buffer[row].fill_(-1)
        if also is not None:
            self.buffer[row] &= also
        if not bool((self.buffer[row] & self.valid).any()):  # host tensor: no device sync
            raise RuntimeError("the grammar allows no next token")

    def rows(self, n: int) -> torch.Tensor:
        return self.buffer[:n]

    def _grow(self, n: int) -> None:
        pin = self.buffer.is_pinned()
        bigger = torch.zeros(n, self.words, dtype=torch.int32, pin_memory=pin)
        bigger[: self.buffer.shape[0]] = self.buffer
        self.buffer = bigger


def dropped_token_ids(tokenizer, keep: list[int]) -> list[int]:
    """Special tokens the detokenizer drops (skip_special_tokens), other than ``keep``.

    xgrammar matches them by their text (``<|im_start|>`` is a valid piece of a JSON
    string to it), so allowing one would let the grammar see text the client never does.
    """
    ids = set(getattr(tokenizer, "all_special_ids", []))
    for token_id, added in getattr(tokenizer, "added_tokens_decoder", {}).items():
        if getattr(added, "special", False):
            ids.add(token_id)
    return sorted(ids - set(keep))


# Strict UTF-8 (RFC 3629): where the decoder is between or inside a character.
UTF8_START = 0           # between characters
UTF8_NEED1 = 1           # one continuation byte (80-BF) to go
UTF8_NEED2 = 2           # two to go
UTF8_NEED3 = 3           # three to go
UTF8_AFTER_E0 = 4        # E0: next A0-BF (80-9F would be an overlong 3-byte form)
UTF8_AFTER_ED = 5        # ED: next 80-9F (A0-BF would encode a surrogate)
UTF8_AFTER_F0 = 6        # F0: next 90-BF (80-8F would be an overlong 4-byte form)
UTF8_AFTER_F4 = 7        # F4: next 80-8F (90-BF would be above U+10FFFF)
UTF8_REJECT = 8
_UTF8_STATES = 8
# Continuation states: (lowest byte, highest byte, state after it).
_UTF8_CONT = {
    UTF8_NEED1: (0x80, 0xBF, UTF8_START),
    UTF8_NEED2: (0x80, 0xBF, UTF8_NEED1),
    UTF8_NEED3: (0x80, 0xBF, UTF8_NEED2),
    UTF8_AFTER_E0: (0xA0, 0xBF, UTF8_NEED1),
    UTF8_AFTER_ED: (0x80, 0x9F, UTF8_NEED1),
    UTF8_AFTER_F0: (0x90, 0xBF, UTF8_NEED2),
    UTF8_AFTER_F4: (0x80, 0x8F, UTF8_NEED2),
}


def utf8_byte_table(ban_control: bool = True) -> torch.Tensor:
    """(9, 257) next state per (state, byte); column 256 is padding and changes nothing.

    Lead bytes 80-C1 (a stray continuation byte, or an overlong 2-byte form) and F5-FF
    (above U+10FFFF) are rejected outright. With ``ban_control``, so is any byte below
    0x20: compact JSON never needs one raw (whitespace between tokens is fixed spaces,
    and inside strings control characters must be escaped).
    """
    t = torch.full((_UTF8_STATES + 1, 257), UTF8_REJECT, dtype=torch.long)
    t[:, 256] = torch.arange(_UTF8_STATES + 1)
    t[UTF8_START, 0x20 if ban_control else 0x00:0x80] = UTF8_START
    t[UTF8_START, 0xC2:0xE0] = UTF8_NEED1
    t[UTF8_START, 0xE0] = UTF8_AFTER_E0
    t[UTF8_START, 0xE1:0xED] = UTF8_NEED2
    t[UTF8_START, 0xED] = UTF8_AFTER_ED
    t[UTF8_START, 0xEE:0xF0] = UTF8_NEED2
    t[UTF8_START, 0xF0] = UTF8_AFTER_F0
    t[UTF8_START, 0xF1:0xF4] = UTF8_NEED3
    t[UTF8_START, 0xF4] = UTF8_AFTER_F4
    for state, (lo, hi, after) in _UTF8_CONT.items():
        t[state, lo : hi + 1] = after
    return t


class Utf8Guard:
    """Which tokens keep the output strict UTF-8, from each decoder state.

    Built from the tokens' raw bytes, since one token can start, continue or finish a
    multi-byte character. ``trans[s, t]`` is the state after token ``t`` from state
    ``s`` (UTF8_REJECT if it breaks UTF-8); ``masks[s]`` packs ``trans[s] != REJECT`` as
    one int32 bitmask row, in xgrammar's layout. Stop tokens are allowed only between
    characters; padding (empty) and ``banned_ids`` never.
    """

    def __init__(
        self,
        token_bytes: list[bytes],
        vocab_size: int,
        stop_token_ids: list[int],
        *,
        banned_ids: list[int] = (),
        ban_control: bool = True,
    ) -> None:
        tokens = list(token_bytes[:vocab_size]) + [b""] * (vocab_size - len(token_bytes))
        table = utf8_byte_table(ban_control)
        lengths = torch.tensor([len(b) for b in tokens], dtype=torch.long)
        offsets = torch.cumsum(lengths, 0) - lengths
        flat = torch.frombuffer(bytearray(b"".join(tokens)) or bytearray(1), dtype=torch.uint8)
        # Run every start state over every token, one byte position at a time, over
        # only the tokens that long (longest first, so they are a prefix of `order`).
        order = torch.argsort(lengths, descending=True)
        state = torch.arange(_UTF8_STATES).unsqueeze(1).repeat(1, vocab_size)
        for j in range(int(lengths.max()) if vocab_size else 0):
            ids = order[: int((lengths > j).sum())]
            byte = flat[offsets[ids] + j].long()
            state[:, ids] = table[state[:, ids], byte]
        state[:, lengths == 0] = UTF8_REJECT
        if banned_ids:
            state[:, list(banned_ids)] = UTF8_REJECT
        stops = [t for t in stop_token_ids if t < vocab_size]
        state[:, stops] = UTF8_REJECT
        state[UTF8_START, stops] = UTF8_START
        self.trans = state.to(torch.int8)
        self.masks = pack_bits(self.trans != UTF8_REJECT)

    def advance(self, state: int, token_id: int) -> int:
        """The state after ``token_id``; UTF8_REJECT if it breaks UTF-8 from ``state``."""
        return int(self.trans[state, token_id])


def pack_bits(allowed: torch.Tensor) -> torch.Tensor:
    """(rows, vocab) bool -> (rows, ceil(vocab / 32)) int32, bit j of word w = id 32w + j."""
    rows, vocab = allowed.shape
    words = -(-vocab // 32)
    padded = torch.zeros(rows, words * 32, dtype=torch.int64)
    padded[:, :vocab] = allowed
    packed = (padded.view(rows, words, 32) << torch.arange(32)).sum(-1)
    return torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)


# _BLOCKED[v, i]: bit i of byte v is 0, i.e. that token is disallowed. One lookup per
# byte unpacks 8 tokens, instead of shift and AND over int32 copies 32x the bitmask.
_BLOCKED = torch.tensor([[not (v >> i) & 1 for i in range(8)] for v in range(256)])
_BLOCKED_ON: dict[torch.device, torch.Tensor] = {}


def _blocked_table(device: torch.device) -> torch.Tensor:
    table = _BLOCKED_ON.get(device)
    if table is None:
        table = _BLOCKED_ON[device] = _BLOCKED.to(device)
    return table


def apply_token_mask(
    logits: torch.Tensor, rows: torch.Tensor | None, bitmask: torch.Tensor
) -> torch.Tensor:
    """Set disallowed logits to -inf.

    ``rows``: (k,) indices of the constrained rows on the logits' device, or None when
    every row is constrained, in order (the bitmask then has one row per logits row).
    ``bitmask``: (k, words) int32 on the logits' device, bit j of word w allowing token
    32 * w + j. Ids past the bitmask (if the logits are wider) count as disallowed.
    Never reads a value on the host.
    """
    k, vocab = bitmask.shape[0], logits.shape[-1]
    # Little-endian bytes of each word: byte b of word w holds tokens 32w + 8b ... + 7.
    as_bytes = bitmask.contiguous().view(torch.uint8).reshape(-1).to(torch.int32)
    blocked = _blocked_table(logits.device).index_select(0, as_bytes).reshape(k, -1)
    width = blocked.shape[1]
    if width >= vocab:
        blocked = blocked[:, :vocab]
    else:
        pad = torch.ones(k, vocab - width, dtype=torch.bool, device=logits.device)
        blocked = torch.cat([blocked, pad], dim=1)
    if rows is None:
        return logits.masked_fill(blocked, float("-inf"))
    masked = logits.index_select(0, rows).masked_fill(blocked, float("-inf"))
    return logits.index_put((rows,), masked)
