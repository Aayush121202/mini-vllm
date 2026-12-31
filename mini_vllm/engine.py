"""The engine: schedule -> batch -> forward -> sample.

``step()`` runs exactly ONE forward pass and returns incremental output for every
request that advanced. Nothing above this class owns a decode loop, which is what lets
the scheduler remake its decision every iteration.
"""

from __future__ import annotations

import itertools
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

import torch

from mini_vllm.cache import PagedKVCache, build_attn_metadata
from mini_vllm.config import ModelConfig, parse_dtype
from mini_vllm.cuda_graphs import DecodeGraphs
from mini_vllm.idle import GpuIdleMeter
from mini_vllm.model import build_model, resolve_model_path, set_attention_backend
from mini_vllm.request import Request, RequestOutput, RequestStatus, SamplingParams
from mini_vllm.sampler import Sampler
from mini_vllm.scheduler import Scheduler
from mini_vllm.structured import (
    DEFAULT_CACHE_SIZE,
    DEFAULT_MAX_SCHEMA_BYTES,
    UTF8_REJECT,
    UTF8_START,
    GrammarCache,
    SchemaError,
    TokenMasker,
)

logger = logging.getLogger(__name__)

DEFAULT_NUM_BLOCKS = 1024
DEFAULT_BLOCK_SIZE = 16
DEFAULT_GRAPH_MAX_CONTEXT = 4096


def get_device(spec: str | torch.device = "auto") -> torch.device:
    if isinstance(spec, torch.device):
        return spec
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        return f"{torch.cuda.get_device_name(device)} (sm_{major}{minor})"
    return device.type


class ModelRunner:
    """Owns the weights and the KV pool, and runs one forward pass at a time."""

    def __init__(
        self,
        config: ModelConfig,
        device: str | torch.device = "auto",
        dtype: str | torch.dtype = "auto",
        num_blocks: int = DEFAULT_NUM_BLOCKS,
        block_size: int = DEFAULT_BLOCK_SIZE,
        *,
        cuda_graphs: bool = False,
        max_batch: int = 32,
        graph_max_context: int = DEFAULT_GRAPH_MAX_CONTEXT,
        attention_backend: str = "default",
    ) -> None:
        self.config = config
        self.device = get_device(device)
        self.dtype = parse_dtype(dtype, self.device)
        if attention_backend != "default" and self.device.type != "cuda":
            raise ValueError(f"attention backend {attention_backend!r} needs CUDA")
        self.model = build_model(config, self.device, self.dtype)
        set_attention_backend(self.model, attention_backend)
        self.attention_backend = attention_backend
        self.cache = PagedKVCache(
            num_layers=config.num_hidden_layers,
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        # Decode steps up to max_batch rows and graph_max_context tokens replay a CUDA
        # graph; everything else, prefill included, runs eagerly.
        self.graphs: DecodeGraphs | None = None
        if cuda_graphs:
            if self.device.type != "cuda":
                raise ValueError(f"cuda_graphs needs a CUDA device, not {self.device}")
            self.graphs = DecodeGraphs(
                self.model, self.cache, max_batch=max_batch,
                max_context_tokens=graph_max_context,
            )

    def __repr__(self) -> str:
        mib = self.cache.num_blocks * self.cache.bytes_per_block / 1024**2
        return (
            f"ModelRunner({self.config.architecture} on {describe_device(self.device)}, "
            f"dtype={self.dtype}, kv={mib:.0f}MiB / {self.cache.capacity_tokens} tokens)"
        )

    @torch.inference_mode()
    def execute(
        self,
        token_ids: list[list[int]],
        start_positions: list[int],
        block_tables: list[list[int]],
        *,
        last_token_only: bool = True,
    ) -> torch.Tensor:
        """Run one forward pass over a batch.

        Every row must contribute the same number of new tokens: a step is either one
        prefill (N=1, many tokens) or a decode over the running set (N=many, one each).
        Returns logits of shape (N, num_new_tokens, vocab), or (N, 1, vocab) when
        last_token_only.
        """
        num_new = len(token_ids[0])
        if any(len(t) != num_new for t in token_ids):
            raise ValueError("all rows in a batch must contribute the same number of tokens")

        if (
            self.graphs is not None
            and num_new == 1
            and last_token_only
            and self.graphs.supports(len(token_ids), max(len(t) for t in block_tables))
        ):
            return self.graphs.run(token_ids, start_positions, block_tables).unsqueeze(1)

        input_ids = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        md = build_attn_metadata(
            block_tables=block_tables,
            start_positions=start_positions,
            num_new_tokens=num_new,
            block_size=self.cache.block_size,
            device=self.device,
        )
        return self.model(input_ids, self.cache, md, last_token_only=last_token_only)

    def reset(self) -> None:
        self.cache.reset()


class LLMEngine:
    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str | torch.device = "auto",
        dtype: str | torch.dtype = "auto",
        num_blocks: int = DEFAULT_NUM_BLOCKS,
        block_size: int = DEFAULT_BLOCK_SIZE,
        max_num_seqs: int = 32,
        static_batching: bool = False,
        enable_prefix_cache: bool = True,
        prefill_chunk_tokens: int | None = 512,
        min_prefill_chunk_tokens: int = 64,
        cuda_graphs: bool = False,
        attention_backend: str = "default",
        grammar_cache_size: int = DEFAULT_CACHE_SIZE,
        max_schema_bytes: int = DEFAULT_MAX_SCHEMA_BYTES,
    ) -> None:
        path = resolve_model_path(model_path)
        self.config = ModelConfig.from_json(path)
        self.runner = ModelRunner(
            self.config, device=device, dtype=dtype, num_blocks=num_blocks,
            block_size=block_size, cuda_graphs=cuda_graphs, max_batch=max_num_seqs,
            attention_backend=attention_backend,
        )
        self.scheduler = Scheduler(
            self.runner.cache,
            max_num_seqs=max_num_seqs,
            static_batching=static_batching,
            enable_prefix_cache=enable_prefix_cache,
            max_seq_len=self.config.max_position_embeddings,
            prefill_chunk_tokens=prefill_chunk_tokens,
            min_prefill_chunk_tokens=min_prefill_chunk_tokens,
        )
        self.sampler = Sampler()
        self._generators: dict[str, torch.Generator] = {}
        self._counter = itertools.count()
        # Monotonic counter, not a rate. Clients difference successive /stats polls to
        # get tokens/s, which keeps all windowing on the client and no timers here.
        self.total_output_tokens = 0
        self.tokenizer = None  # lazily loaded; only generate() needs it
        # Structured output, built on first use (xgrammar is optional).
        self._grammar_cache_size = grammar_cache_size
        self._max_schema_bytes = max_schema_bytes
        self._grammars: GrammarCache | None = None
        self._grammars_lock = threading.Lock()
        self._masker: TokenMasker | None = None
        # Metrics hooks (the server's): host seconds spent filling token masks, once per
        # step with constrained requests; and seconds per grammar compile.
        self.on_mask_fill: Callable[[float], None] | None = None
        self.on_grammar_compile: Callable[[float], None] | None = None
        # GPU idle time between steps (mini_vllm.idle), measured only when attached.
        self.idle_meter: GpuIdleMeter | None = None

    # -- contract -----------------------------------------------------------------

    @property
    def grammars(self) -> GrammarCache:
        """Compiled-grammar cache. Raises StructuredOutputUnavailable without xgrammar."""
        with self._grammars_lock:
            if self._grammars is None:
                try:
                    self._grammars = GrammarCache(
                        self.get_tokenizer(), self.config.vocab_size,
                        max_entries=self._grammar_cache_size,
                        max_schema_bytes=self._max_schema_bytes,
                    )
                except SchemaError:
                    raise
                except Exception as exc:
                    raise SchemaError(f"structured output is unavailable: {exc}") from exc
                self._grammars.on_compile = self._grammar_compiled
            return self._grammars

    def _grammar_compiled(self, seconds: float) -> None:
        if self.on_grammar_compile is not None:
            self.on_grammar_compile(seconds)

    def add_request(
        self,
        request_id: str | None,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams | None = None,
        grammar=None,
    ) -> str:
        """``grammar``: a compiled grammar from ``self.grammars.get(...)``, or None."""
        if not prompt_token_ids:
            raise ValueError("prompt_token_ids must be non-empty")
        request_id = request_id or f"req-{next(self._counter)}"
        params = sampling_params or SamplingParams()
        request = Request(request_id, list(prompt_token_ids), params)
        if grammar is not None:
            request.grammar = self.grammars.matcher(grammar)
            request.utf8_state = UTF8_START
        self.scheduler.add(request)
        if params.seed is not None:
            gen = torch.Generator(device=self.runner.device)
            gen.manual_seed(params.seed)
            self._generators[request_id] = gen
        return request_id

    def step(self) -> list[RequestOutput]:
        """One forward pass: a prefill chunk for one request, or a decode for the rest.

        Returns no output for a chunk that leaves part of the prompt still to run.
        """
        outputs = self._step()
        if self.idle_meter is not None:
            self.idle_meter.boundary(self.has_unfinished_requests())
        return outputs

    def _step(self) -> list[RequestOutput]:
        meter = self.idle_meter
        scheduled = self.scheduler.schedule()
        if not scheduled:
            return []

        requests = scheduled.requests
        if scheduled.is_prefill:
            # The next chunk of whatever is not yet cached: the prompt, plus generated
            # tokens when resuming a preempted request. Always exactly one request.
            first = requests[0]
            start = first.num_computed_tokens
            batch = [first.token_ids[start : start + scheduled.num_prefill_tokens]]
        else:
            batch = [[r.last_token_id] for r in requests]
        starts = [r.num_computed_tokens for r in requests]
        # Only the blocks covering positions [0, start + new). A request's table holds
        # its whole prompt from admission, so passing all of it would make an early
        # prefill chunk gather and attend over K/V it cannot see yet.
        block_size = self.scheduler.block_size
        tables = [
            self.scheduler.block_tables[r.request_id][: -(-(start + len(tokens)) // block_size)]
            for r, start, tokens in zip(requests, starts, batch)
        ]

        if meter is not None:
            meter.launch()  # the step's first GPU work follows
        logits = self.runner.execute(batch, starts, tables)[:, -1, :]
        if meter is not None:
            meter.forward()
        for request, tokens in zip(requests, batch):
            request.num_computed_tokens += len(tokens)
        if scheduled.is_prefill:
            if requests[0].num_uncomputed_tokens > 0:
                if meter is not None:
                    meter.done(constrained=requests[0].grammar is not None)
                return []  # more chunks to come, so there is nothing to sample yet
            self.scheduler.register_prefix(requests[0])

        # Filled after the forward is queued, which was meant to hide the fill behind it.
        # On the L4 it does not appear to be hidden: the step grows by about the fill
        # time (NOTES.md, 2026-12-31; not profiled). A failure here is that request's
        # alone (see _fail).
        failed: dict[int, str] = {}
        token_mask = self._fill_token_masks(requests, failed)

        sampled = self.sampler(
            logits,
            [r.sampling_params for r in requests],
            [self._generators.get(r.request_id) for r in requests],
            token_mask=token_mask,
        )
        if meter is not None:
            # Before the sampled ids come back to the host: that sync opens the gap.
            meter.done(constrained=any(r.grammar is not None for r in requests))

        outputs = []
        for i, (request, token_id) in enumerate(zip(requests, sampled.tolist())):
            if i in failed:
                outputs.append(self._fail(request, failed[i]))
                continue
            if request.grammar is not None:
                error = self._advance_grammar(request, token_id)
                if error is not None:
                    outputs.append(self._fail(request, error))
                    continue
            request.append_token(token_id)
            self.total_output_tokens += 1
            if request.grammar is not None and request.grammar.is_terminated():
                # Ends on the grammar's own stop token, whatever ignore_eos says: no
                # token is valid after it.
                request.status = RequestStatus.FINISHED_STOPPED
            else:
                request.check_stop()
            outputs.append(RequestOutput.from_request(request, [token_id]))
            if request.status.is_finished:
                self._release(request)
        return outputs

    def _fill_token_masks(self, requests: list[Request], failed: dict[int, str]):
        """Host bitmask rows for the constrained requests, as the sampler's token_mask."""
        constrained = [i for i, r in enumerate(requests) if r.grammar is not None]
        if not constrained:
            return None
        t0 = time.perf_counter()
        if self._masker is None:
            self._masker = TokenMasker(
                self.config.vocab_size, self.scheduler.max_num_seqs, self.runner.device
            )
        rows = []
        for i in constrained:
            state = requests[i].utf8_state
            guard = None if state is None else self._grammars.utf8.masks[state]
            try:
                self._masker.fill(len(rows), requests[i].grammar, guard)
            except Exception as exc:  # noqa: BLE001 - any grammar failure fails the request
                failed[i] = f"structured output failed: {exc}"
                continue
            rows.append(i)
        if self.on_mask_fill is not None:
            self.on_mask_fill(time.perf_counter() - t0)
        if not rows:
            return None
        return rows, self._masker.rows(len(rows))

    def _advance_grammar(self, request: Request, token_id: int) -> str | None:
        if request.utf8_state is not None:
            state = self._grammars.utf8.advance(request.utf8_state, token_id)
            if state == UTF8_REJECT:
                return f"structured output failed: token {token_id} is not valid UTF-8 here"
            request.utf8_state = state
        try:
            accepted = request.grammar.accept_token(token_id)
        except Exception as exc:  # noqa: BLE001
            return f"structured output failed: {exc}"
        return None if accepted else f"structured output failed: token {token_id} rejected"

    def _fail(self, request: Request, error: str) -> RequestOutput:
        """Finish one request with finish_reason "error"; the rest of the batch goes on."""
        logger.warning("request %s failed: %s", request.request_id, error)
        request.status = RequestStatus.FINISHED_ERROR
        request.error = error
        output = RequestOutput.from_request(request, [])
        self._release(request)
        return output

    def _release(self, request: Request) -> None:
        self.scheduler.finish(request)
        self._generators.pop(request.request_id, None)
        request.grammar = None
        request.utf8_state = None

    def abort(self, request_id: str) -> None:
        self.scheduler.abort(request_id)
        self._generators.pop(request_id, None)

    def abort_all(self) -> None:
        for request in [*self.scheduler.running, *self.scheduler.waiting]:
            self.abort(request.request_id)

    def has_unfinished_requests(self) -> bool:
        return self.scheduler.has_unfinished()

    def stats(self) -> dict[str, float | int]:
        prefix_cache = self.scheduler.prefix_cache
        return {
            "running": len(self.scheduler.running),
            "waiting": len(self.scheduler.waiting),
            "kv_utilization": round(self.runner.cache.utilization(), 4),
            "blocks_used": self.runner.cache.allocator.num_used,
            "blocks_total": self.runner.cache.num_blocks,
            "preemptions": self.scheduler.num_preemptions,
            "cached_prompt_tokens": self.scheduler.num_cached_tokens,
            "prefix_cache_hits": prefix_cache.num_hits if prefix_cache else 0,
            "total_output_tokens": self.total_output_tokens,
        }

    # -- convenience ---------------------------------------------------------------

    def generate(
        self, prompt: str, sampling_params: SamplingParams | None = None, *, chat: bool = True
    ) -> str:
        """Blocking single-prompt helper. Real callers drive step() themselves."""
        tokenizer = self.get_tokenizer()
        prompt_token_ids = self.encode(prompt, chat=chat)

        params = sampling_params or SamplingParams()
        if not params.stop_token_ids and tokenizer.eos_token_id is not None:
            params.stop_token_ids = [tokenizer.eos_token_id]

        request_id = self.add_request(None, prompt_token_ids, params)
        pieces: list[int] = []
        while self.has_unfinished_requests():
            for out in self.step():
                if out.request_id == request_id:
                    pieces.extend(out.new_token_ids)
        return tokenizer.decode(pieces, skip_special_tokens=True)

    def encode(self, prompt: str, *, chat: bool = True) -> list[int]:
        tokenizer = self.get_tokenizer()
        if chat and tokenizer.chat_template:
            # Render to text and tokenize separately: apply_chat_template(tokenize=True)
            # returns a plain list in transformers 4.x but a BatchEncoding in 5.x.
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )
            return tokenizer(prompt, add_special_tokens=False).input_ids
        return tokenizer(prompt).input_ids

    def get_tokenizer(self):
        if self.tokenizer is None:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_path)
        return self.tokenizer
