# Structured output

`response_format` on `/v1/chat/completions` constrains generation to JSON, using
[xgrammar](https://github.com/mlc-ai/xgrammar) (`pip install 'mini-vllm[structured]'`):

```json
{"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
  "type": "object",
  "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0}},
  "required": ["name", "age"]}}}}
```

`{"type": "json_object"}` allows any JSON object. `{"type": "text"}`, or no
`response_format`, is unconstrained.

## How it works

1. **Compile.** The server compiles the schema on a worker thread, never on the engine
   loop, through a bounded cache (see below). A schema it cannot enforce is a 400.
2. **Match.** The request gets its own `GrammarMatcher`, which tracks where in the
   grammar the output so far has reached.
3. **Mask.** At each step that samples, the engine asks every constrained request's
   matcher for its allowed next tokens: one bit per vocab id in an int32 row of a reused
   host buffer. On CUDA this runs after the forward pass is queued, so it is hidden
   behind the forward. The L4 profile found the fill hidden on every step. Each row is then AND-ed with the **UTF-8 guard** (below).
   Unconstrained requests in the same batch get no row.
4. **Sample.** The sampler uploads those rows, and the row indices, in non-blocking
   copies from pinned memory. A blocking upload would make the host wait for the whole
   forward first. It then sets every
   disallowed logit to -inf **before** temperature, top-k, top-p or the greedy argmax.
   Masking after top-k could leave only disallowed tokens. Nothing reads a device value
   on the host.
5. **Advance.** The guard moves the request's UTF-8 state, and the matcher accepts the
   sampled token. Once the grammar has terminated,
   which happens on its stop token, the request finishes with `finish_reason: "stop"`.
   It does so even with `ignore_eos`, since no token is valid after that point.

Details that matter:

- **The model's vocab size.** Qwen2.5's logits are 151,936 wide; its tokenizer has 151,665
  entries. xgrammar is told the model's size, so the 271 padding ids are always masked.
- **Stop tokens.** A finished grammar allows exactly `<|im_end|>` and the tokenizer's EOS
  token, passed explicitly rather than left to xgrammar's guess.
- **Whitespace.** Schemas compile with fixed separators (`", "` and `": "`). With free
  whitespace, small models can emit newlines inside JSON until `max_tokens`.
- **Preemption.** A preempted request keeps its matcher: recompute rebuilds only the KV.
  The prefix cache is unaffected, because the mask touches only sampling.
- **Failures stay with their request.** If filling a mask raises, a mask allows no token,
  or the matcher rejects or raises on the sampled token, that request alone ends with
  `finish_reason: "error"`. Over HTTP that is a 500, or an error event in a stream. The
  rest of the batch carries on.
- **A reused buffer cannot leak masks.** When xgrammar reports "no mask needed" for a
  row, the row is set to all-allowed explicitly, instead of trusting it was written.

## The UTF-8 guard

xgrammar 0.2.9 matches bytes, and it lets some invalid bytes through:
- in any string, UTF-16 surrogates encoded in UTF-8 (`ED A0`-`ED BF`);
- in `pattern` strings, also overlong 4-byte forms (`F0 80`-`F0 8F`);
- in `minLength`/`maxLength` strings, raw control characters (0x00-0x1f, except `\n`
  and `\r`), which makes the JSON invalid.

The guard is a strict RFC 3629 UTF-8 decoder with 8 states: between characters, 1, 2 or
3 continuation bytes to go, and the four lead bytes whose next byte has a narrower range:
- `E0`: next byte `A0`-`BF`, else the form is overlong;
- `ED`: next byte `80`-`9F`, else the character is a surrogate;
- `F0`: next byte `90`-`BF`, else the form is overlong;
- `F4`: next byte `80`-`8F`, else the character is above U+10FFFF.

Lead bytes `80`-`C1` and `F5`-`FF` are never valid. On constrained rows, any byte below
0x20 is rejected too. Compact JSON never needs one raw: the grammar's separators are
spaces, and control characters inside strings must be escaped. In a check against
xgrammar's grammar, no such byte was ever accepted outside a string.

- **Built from the tokens' raw bytes** (`TokenizerInfo.decoded_vocab`), because one
  token can start, continue or finish a multi-byte character. Every token runs through
  the decoder from each of the 8 states. The result is a transition table and one packed
  mask per state. This takes 0.18 s for Qwen's 151,936 tokens, at warm-up (M-series CPU).
- **Per request.** The state lives on the request and is kept across preemption. Each
  step ANDs the request's row with its state's mask, then advances the state on the
  sampled token. A token the guard rejects fails that request alone.
- **The stop token is allowed only between characters.**
- **Padding ids, and special tokens the detokenizer drops, are always masked.** xgrammar
  matches added tokens by their text, so it would let `<|im_start|>` into a JSON string,
  and the client would never see it.
- **Cost.** On the host (M-series CPU), about 2.3 µs per constrained row for the AND
  over 4,748 words, and 1.4 µs per token to advance. On the L4 VM's CPU the guard adds
  about 13 µs of mask fill per row. See *Measured cost* below.

Measured on the tests' random-weight model (CPU, float32, 24 seeds per schema):

| schema | without the guard | with the guard |
|---|---|---|
| `minLength`/`maxLength` string | 15/24 unparseable (control bytes) | 0/24 |
| `propertyNames` with lengths | 12/24 unparseable (control bytes) | 0/24 |
| plain string | 2/24 invalid UTF-8 | 0/24 |

## Measured cost

NVIDIA L4, float16, CUDA graphs, every request in the batch constrained. The command is
`python bench/structured_overhead.py --dtype float16 --cuda-graphs --backends default paged
--batch-sizes 8 32 --trials 2`, run 4 times (main, branch, branch, main). The table gives
the median host step time, grammar + guard against unconstrained:

| batch | default | paged |
|---:|---|---|
| 8 | 6.59 → 6.79 ms (+3.0%) | 6.39 → 6.58 ms (+3.0%) |
| 32 | 8.60 → 9.03 ms (+5.0%) | 7.03 → 7.52 ms (+6.9%) |

- Before the mask-apply fix (`251d768`) these costs were +8.0 to +8.9% at batch 8 and
  +12.3% (default) / +16.5% (paged) at batch 32.
- The cause: the sampler's row-index upload blocked until the forward pass finished,
  and then a heavy unpack ran on an idle GPU.
- What remains at batch 32 is mostly serial host work after the sampled ids return:
  xgrammar's accept and the guard's advance, about 0.33 ms.

Profile and tables: NOTES.md, 2027-01-02. `bench/profile_structured.py` splits a
constrained step with CUDA events.

## The grammar cache

- An LRU of compiled grammars, `--grammar-cache-size` entries (default 64). xgrammar's
  own cache is turned off, because it is unbounded by default.
- The key is the schema as compact JSON (`json.dumps(schema, separators=(",", ":"))`,
  keys not sorted). A schema sent as a JSON string is parsed first, so a dict and a
  string share an entry.
- **Property order is part of the key.** xgrammar emits properties in schema order, so
  `{a, b}` and `{b, a}` are different grammars.
- Schemas over `--max-schema-bytes` (32 KiB compacted, by default) are refused before
  compiling. The cache bounds the number of entries, not compile time or memory.
- Metrics:
  - `mini_vllm_grammar_cache_{hits,misses,evictions}_total` and `_entries`;
  - `mini_vllm_grammar_compile_seconds`;
  - `mini_vllm_token_mask_fill_seconds`, host time per step with constrained requests.
- Warm-up builds xgrammar's tokenizer tables and runs one constrained request, which took
  about 0.4 s for Qwen's vocab on an M-series Mac. Then it empties the cache.

## Supported JSON Schema

xgrammar 0.2.9 compiles more keywords than it enforces. Every keyword below was checked
by generating a value that breaks it and confirming the grammar rejects it.
`tests/test_structured_output.py` repeats the check for each one, so an xgrammar upgrade
that stops enforcing a keyword fails the tests.

**Enforced:**
- `type` (a single type or a list), `enum`, `const`
- `properties`, `required`, `additionalProperties`, `unevaluatedProperties`,
  `propertyNames`, `minProperties`, `maxProperties`
- `minLength`, `maxLength` (in code points; strings under a length bound take no
  escapes), `pattern`, and `format` for `email`, `date`, `time`, `date-time`, `duration`, `uuid`,
  `ipv4`, `ipv6`, `hostname`, `uri`, `uri-reference` and `json-pointer`
- `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`
- `items`, `prefixItems`, `minItems`, `maxItems`
- `anyOf`, local `$ref` (`#/...`) with `$defs` or `definitions`

**Annotations, allowed and without effect:** `title`, `description`, `default`,
`examples`, `$schema`, `$id`, `$comment`, `deprecated`, `readOnly`, `writeOnly`.

**Refused with a 400**, wherever they appear in the schema. Each one compiles in
xgrammar 0.2.9 but is not enforced, or is enforced wrongly:

| keyword | what xgrammar does |
|---|---|
| `uniqueItems`, `not`, `if`/`then`/`else`, `dependentRequired`, `dependentSchemas`, remote `$ref` | ignored: a breaking value is accepted |
| `oneOf` | treated as `anyOf`: a value matching two branches is accepted |
| `allOf` | ignored when it has more than one entry |
| `contains`, `patternProperties` | valid values rejected |
| `format: idn-email`, `format: regex`, unknown formats | ignored |
| `required` naming a key not in `properties` | not enforced |
| any other keyword | unknown, so assumed not enforced |

Schemas nested deeper than 32 levels are refused too.

## Limitations

- **Stop strings still apply.** `stop` is matched on the output text as usual. If a stop
  string occurs inside the JSON, the response ends there with `finish_reason: "stop"`
  and the JSON is incomplete.
- **`max_tokens` can cut the JSON short.** The response then ends with
  `finish_reason: "length"`, and the JSON is incomplete. Both behaviours match OpenAI's.
- **Strings under `pattern`, `minLength` or `maxLength` cannot contain escapes** such as
  `\"` or `\n`: xgrammar's rules for them do not produce JSON escapes. The output stays
  valid JSON.
- **Raw tabs and newlines are never generated**, even inside strings, where JSON forbids
  them raw anyway. They can still appear escaped (`\t`, `\n`) in unbounded strings.
- **Compile time is not bounded**, except through the schema-size cap. A compile cannot
  be cancelled once it starts.
- **Overlap scheduling (not built: the idle gate failed, see NOTES.md) would need a second
  mask buffer.** Today, reusing one host buffer
  is safe because each step waits for its sampled ids, which also waits for the upload.
