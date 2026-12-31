"""OpenAI-compatible HTTP server.

One background task drives ``engine.step()``; HTTP handlers only put requests into the
scheduler and read from a per-request queue. Nothing in a request handler ever touches
the model, which is what keeps one slow client from stalling the batch.

Before the loop serves anything it warms the engine up (see ``warm_up_engine``); until
that is done ``/ready`` answers 503, so a load balancer sends no traffic to a cold
server. ``/metrics`` exports Prometheus metrics (mini_vllm/metrics.py).

Run with: ``python -m mini_vllm.server --model Qwen/Qwen2.5-0.5B-Instruct``
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field

from mini_vllm.cuda_graphs import batch_bucket, context_bucket
from mini_vllm.detokenizer import IncrementalDetokenizer
from mini_vllm.engine import LLMEngine
from mini_vllm.idle import GpuIdleMeter
from mini_vllm.metrics import ServerMetrics
from mini_vllm.request import SamplingParams
from mini_vllm.structured import (
    DEFAULT_CACHE_SIZE,
    DEFAULT_MAX_SCHEMA_BYTES,
    SchemaError,
)

STATIC_DIR = Path(__file__).parent / "static"

# How long the engine loop sleeps when there is nothing to do. Short enough that a new
# request is picked up promptly, long enough not to spin a core.
IDLE_POLL_SECONDS = 0.005

logger = logging.getLogger(__name__)


class EngineError(RuntimeError):
    """A forward pass failed; every request that was in flight is lost."""


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int = Field(default=128, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = -1
    seed: int | None = None
    stop: list[str] | str | None = None
    stream: bool = False
    # OpenAI's field: {"include_usage": true} adds a last chunk carrying token counts.
    stream_options: dict | None = None
    # vLLM's extension: generate exactly max_tokens, for load tests that replay a trace's
    # output lengths. Off by default.
    ignore_eos: bool = False
    # OpenAI's structured output: {"type": "text" | "json_object" | "json_schema", ...}.
    response_format: dict | None = None

    def to_sampling_params(self, eos_token_id: int | None) -> SamplingParams:
        return SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            max_tokens=self.max_tokens,
            stop_token_ids=(
                [eos_token_id] if eos_token_id is not None and not self.ignore_eos else []
            ),
            seed=self.seed,
        )

    @property
    def include_usage(self) -> bool:
        return bool((self.stream_options or {}).get("include_usage"))

    @property
    def stop_strings(self) -> list[str]:
        if self.stop is None:
            return []
        return [self.stop] if isinstance(self.stop, str) else list(self.stop)


def warm_up_engine(engine: LLMEngine) -> dict:
    """Run every shape the server can meet once, before it takes traffic.

    - one prefill at the longest prompt the pool can hold, so every chunk shape has run;
    - a decode at each batch bucket that fits the pool;
    - with CUDA graphs, a graph for every batch bucket up to ``max_num_seqs`` times every
      context bucket up to the graph limit, so no request ever waits on a recording;
    - then the prefix cache is emptied, so warm-up prompts cannot make false hits.

    Calls the class's ``step`` rather than the instance attribute: tests replace
    ``engine.step`` to inject failures, and warm-up must not trip them.
    """
    t0 = time.perf_counter()
    step = type(engine).step.__get__(engine)
    scheduler, cache = engine.scheduler, engine.runner.cache
    vocab, block = engine.config.vocab_size, cache.block_size

    def drain() -> None:
        while engine.has_unfinished_requests():
            step()

    longest = scheduler.max_seq_len
    params = SamplingParams(temperature=0.0, max_tokens=1, stop_token_ids=[])
    engine.add_request("warmup-prefill", [(7 * i + 3) % vocab for i in range(longest)], params)
    drain()

    max_seqs = scheduler.max_num_seqs
    sizes = sorted({min(batch_bucket(n), max_seqs) for n in range(1, max_seqs + 1)})
    decode_sizes = []
    for size in sizes:
        # Enough tokens that the batch is still full once the last request is prefilled.
        out = 2 * size + 2
        if size * -(-(1 + out) // block) > cache.num_blocks:
            continue
        p = SamplingParams(temperature=0.0, max_tokens=out, stop_token_ids=[])
        for i in range(size):
            engine.add_request(f"warmup-decode-{size}-{i}", [(i + 1) % vocab], p)
        drain()
        decode_sizes.append(size)

    report: dict = {"prefill_tokens": longest, "decode_batches": decode_sizes}
    graphs = engine.runner.graphs
    if graphs is not None:
        batches = sorted({batch_bucket(n) for n in range(1, max_seqs + 1)})
        blocks = sorted({context_bucket(b) for b in range(1, graphs.max_blocks + 1)})
        graphs.capture(batches, [b * block for b in blocks])
        report["graph_buckets"] = len(graphs.buckets)
        report["graph_captures"] = graphs.stats.captures
        report["graph_capture_seconds"] = graphs.stats.capture_seconds

    # Structured output, if xgrammar is installed: build the tokenizer info and compiler
    # (about 0.4 s for Qwen's vocab) and run one constrained request, so the first real
    # one pays neither. The cache is emptied again, counters included.
    try:
        g0 = time.perf_counter()
        grammars = engine.grammars
        fmt = {"type": "json_schema",
               "json_schema": {"name": "warmup", "schema": {"type": "boolean"}}}
        p = SamplingParams(temperature=0.0, max_tokens=8)
        engine.add_request("warmup-structured", [1 % vocab], p, grammars.get(fmt))
        drain()
        grammars.clear()
        report["structured_output_seconds"] = time.perf_counter() - g0
    except SchemaError as exc:
        logger.info("structured output disabled: %s", exc)
        report["structured_output_seconds"] = None

    if scheduler.prefix_cache is not None:
        scheduler.prefix_cache.evict(len(scheduler.prefix_cache.blocks))
    report["seconds"] = time.perf_counter() - t0
    return report


class AsyncEngine:
    """Async shell around the synchronous engine.

    Forward passes run on one worker thread so the event loop stays free. The engine is
    not thread-safe, so handlers never mutate it: they queue adds and aborts, and the
    loop applies them between steps.
    """

    def __init__(
        self, engine: LLMEngine, metrics: ServerMetrics | None = None, *, warm_up: bool = True,
        measure_gpu_idle: bool = False,
    ) -> None:
        self.engine = engine
        self.measure_gpu_idle = measure_gpu_idle
        self.metrics = metrics or ServerMetrics(engine)
        self.warm_up = warm_up
        self.ready = False
        self.queues: dict[str, asyncio.Queue] = {}
        self._commands: list[tuple] = []
        self._task: asyncio.Task | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engine")
        self._cuda = engine.runner.device.type == "cuda"
        self._gpu_events: deque = deque()
        # What each step was and whom it preempted, seen by wrapping the scheduler's
        # schedule() rather than adding state to the engine.
        self._step_kind: str | None = None
        self.preemptions: dict[str, int] = {}
        schedule = engine.scheduler.schedule

        def watched_schedule():
            out = schedule()
            self._step_kind = ("prefill" if out.is_prefill else "decode") if out else None
            for request in out.preempted:
                rid = request.request_id
                self.preemptions[rid] = self.preemptions.get(rid, 0) + 1
            return out

        engine.scheduler.schedule = watched_schedule

    def start(self) -> None:
        self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
        self._executor.shutdown(wait=True)

    def num_waiting(self) -> int:
        """Requests not yet running: in the scheduler's queue or about to be added."""
        adds = sum(1 for method, *_ in self._commands if method == self.engine.add_request)
        return len(self.engine.scheduler.waiting) + adds

    def _apply_commands(self) -> None:
        commands, self._commands = self._commands, []
        for method, *args in commands:
            try:
                method(*args)
            except Exception as exc:
                logger.exception("engine command failed")
                queue = self.queues.get(args[0])
                if queue is not None:
                    queue.put_nowait(EngineError(str(exc)))

    def _timed_step(self):
        events = None
        if self._cuda:
            events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            events[0].record()
        t0 = time.perf_counter()
        outputs = self.engine.step()
        host = time.perf_counter() - t0
        if events is not None:
            events[1].record()
        return outputs, self._step_kind, host, events

    def _observe_gpu_steps(self) -> None:
        # Only events the GPU has passed: query() never blocks the loop.
        while self._gpu_events and self._gpu_events[0][2].query():
            kind, start, end = self._gpu_events.popleft()
            self.metrics.step_gpu.labels(kind).observe(start.elapsed_time(end) / 1000)

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        if self.warm_up:
            try:
                report = await loop.run_in_executor(self._executor, warm_up_engine, self.engine)
            except Exception:
                logger.exception("warm-up failed; /ready stays 503")
                report = None
            if report is not None:
                logger.info("warm-up done: %s", json.dumps(report))
                self.metrics.mark_ready(report)
                self.ready = True
        else:
            self.metrics.mark_ready({})
            self.ready = True
        if self.measure_gpu_idle:  # after warm-up, so its steps are not counted
            self.engine.idle_meter = GpuIdleMeter(self.engine.runner.device)
        while True:
            self._apply_commands()
            if self._gpu_events:
                self._observe_gpu_steps()
            if self.engine.idle_meter is not None:
                self.engine.idle_meter.poll()  # never blocks: only steps the GPU passed
            if not self.engine.has_unfinished_requests():
                await asyncio.sleep(IDLE_POLL_SECONDS)
                continue
            try:
                outputs, kind, host, events = await loop.run_in_executor(
                    self._executor, self._timed_step
                )
            except Exception:
                # Fail what was in flight and keep serving, rather than letting this
                # task die and leave every client waiting forever.
                logger.exception("engine step failed; aborting in-flight requests")
                self.engine.abort_all()
                for queue in self.queues.values():
                    queue.put_nowait(EngineError("generation failed"))
                continue
            if kind is not None:
                self.metrics.step.labels(kind).observe(host)
                if events is not None:
                    self._gpu_events.append((kind, *events))
            for output in outputs:
                queue = self.queues.get(output.request_id)
                if queue is not None:
                    queue.put_nowait(output)

    async def generate(
        self,
        prompt_token_ids,
        params,
        stop_strings,
        *,
        request_id: str | None = None,
        received: float | None = None,
        usage: dict | None = None,
        grammar=None,
    ) -> AsyncIterator:
        """Yield (text, finish_reason) pairs.

        ``usage`` is filled in as tokens arrive, from the engine's own token ids, not by
        re-tokenizing text. ``received`` (perf_counter) is when the HTTP request arrived;
        TTFT and end-to-end latency count from it.
        """
        request_id = request_id or f"chatcmpl-{uuid.uuid4().hex[:24]}"
        received = time.perf_counter() if received is None else received
        usage = {} if usage is None else usage
        usage.update(prompt_tokens=len(prompt_token_ids), completion_tokens=0)
        queue: asyncio.Queue = asyncio.Queue()
        self.queues[request_id] = queue
        detok = IncrementalDetokenizer(self.engine.get_tokenizer(), stop_strings=stop_strings)
        self._commands.append(
            (self.engine.add_request, request_id, prompt_token_ids, params, grammar)
        )
        first = last = None
        finish_reason = None

        try:
            while True:
                output = await queue.get()
                if isinstance(output, EngineError):
                    raise output
                if output.new_token_ids:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    else:
                        self.metrics.itl.observe(now - last)
                    last = now
                    usage["completion_tokens"] += len(output.new_token_ids)
                for token_id in output.new_token_ids:
                    text = detok.add_token(token_id)
                    if text:
                        yield text, None
                if detok.stopped:
                    finish_reason = "stop"
                    yield "", "stop"
                    return
                if output.finished and output.finish_reason == "error":
                    # This request alone failed (its grammar); the batch carried on.
                    finish_reason = "error"
                    raise EngineError(output.error or "generation failed")
                if output.finished:
                    tail = detok.flush()
                    if tail:
                        yield tail, None
                    finish_reason = output.finish_reason
                    yield "", output.finish_reason
                    return
        finally:
            # Covers the client-disconnect case: Starlette closes this generator when
            # the connection drops, and without the abort the request would keep
            # occupying a batch slot and burning compute until it hit max_tokens.
            self.queues.pop(request_id, None)
            self._commands.append((self.engine.abort, request_id))
            self._record(request_id, received, first, last, usage, finish_reason)

    def _record(self, request_id, received, first, last, usage, finish_reason) -> None:
        n = usage["completion_tokens"]
        record = {
            "request_id": request_id,
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": n,
            "ttft": None if first is None else first - received,
            "tpot": (last - first) / (n - 1) if first is not None and n > 1 else None,
            "e2e": time.perf_counter() - received,
            "finish_reason": finish_reason or "abort",
            "preemptions": self.preemptions.pop(request_id, 0),
        }
        self.metrics.observe_request(record)
        logger.info("request %s", json.dumps(record))


def build_app(
    engine: LLMEngine,
    served_model_name: str,
    *,
    warm_up: bool = True,
    max_waiting: int | None = None,
    measure_gpu_idle: bool = False,
) -> FastAPI:
    """``max_waiting``: refuse new requests with 429 once this many are waiting for
    admission, rather than let queueing delay grow without bound. None means never.
    ``measure_gpu_idle``: export GPU idle time between steps (mini_vllm.idle)."""
    metrics = ServerMetrics(engine)
    async_engine = AsyncEngine(engine, metrics, warm_up=warm_up,
                               measure_gpu_idle=measure_gpu_idle)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async_engine.start()
        yield
        await async_engine.stop()

    app = FastAPI(title="mini-vllm", lifespan=lifespan)
    app.state.async_engine = async_engine

    @app.get("/", include_in_schema=False)
    async def index():
        """The demo UI: streaming chat beside live scheduler internals."""
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        if not async_engine.ready:
            return JSONResponse({"status": "warming up"}, status_code=503)
        return {"status": "ready", "warm_up": metrics.warm_up}

    @app.get("/stats")
    async def stats():
        return engine.stats()

    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics():
        return Response(metrics.render(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [{"id": served_model_name, "object": "model", "owned_by": "mini-vllm"}],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest):
        received = time.perf_counter()
        tokenizer = engine.get_tokenizer()
        if not request.messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")

        text = tokenizer.apply_chat_template(
            [m.model_dump() for m in request.messages],
            add_generation_prompt=True,
            tokenize=False,
        )
        prompt_token_ids = tokenizer(text, add_special_tokens=False).input_ids
        try:
            engine.scheduler.validate_prompt(len(prompt_token_ids))
        except ValueError as exc:
            metrics.rejected.labels("prompt_too_long").inc()
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if max_waiting is not None and async_engine.num_waiting() >= max_waiting:
            metrics.rejected.labels("queue_full").inc()
            raise HTTPException(
                status_code=429,
                detail=f"{max_waiting} requests already waiting; retry later",
                headers={"Retry-After": "1"},
            )
        grammar = None
        if request.response_format is not None:
            try:
                # A worker thread: compiling a new schema can take a while, and must not
                # hold up the event loop or the engine.
                grammar = await asyncio.to_thread(engine.grammars.get, request.response_format)
            except SchemaError as exc:
                metrics.rejected.labels("response_format").inc()
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        params = request.to_sampling_params(tokenizer.eos_token_id)
        created = int(time.time())
        request_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        usage: dict = {}
        stream = async_engine.generate(
            prompt_token_ids, params, request.stop_strings,
            request_id=request_id, received=received, usage=usage, grammar=grammar,
        )

        if request.stream:
            return StreamingResponse(
                _stream_chunks(
                    stream, request_id, created, served_model_name,
                    usage if request.include_usage else None,
                ),
                media_type="text/event-stream",
            )

        content, finish_reason = "", "stop"
        try:
            async for delta, reason in stream:
                content += delta
                if reason is not None:
                    finish_reason = reason
        except EngineError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return JSONResponse(
            {
                "id": request_id,
                "object": "chat.completion",
                "created": created,
                "model": served_model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": _usage(usage),
            }
        )

    return app


def _usage(usage: dict) -> dict:
    """Token counts from the engine: the prompt ids it scheduled, the tokens it made."""
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "total_tokens": usage["prompt_tokens"] + usage["completion_tokens"],
    }


async def _stream_chunks(
    stream, request_id: str, created: int, model: str, usage: dict | None = None
) -> AsyncIterator[str]:
    """SSE chunks. With ``usage`` (stream_options.include_usage), a last chunk carries
    the token counts, with empty choices, as OpenAI's API does."""

    def chunk(delta: dict, finish_reason: str | None) -> str:
        payload = {
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(payload)}\n\n"

    yield chunk({"role": "assistant", "content": ""}, None)
    try:
        async for text, finish_reason in stream:
            if text:
                yield chunk({"content": text}, None)
            if finish_reason is not None:
                yield chunk({}, finish_reason)
    except EngineError as exc:
        yield f"data: {json.dumps({'error': {'message': str(exc)}})}\n\n"
        yield "data: [DONE]\n\n"
        return
    if usage is not None:
        payload = {
            "id": request_id, "object": "chat.completion.chunk", "created": created,
            "model": model, "choices": [], "usage": _usage(usage),
        }
        yield f"data: {json.dumps(payload)}\n\n"
    yield "data: [DONE]\n\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="mini-vllm OpenAI-compatible server")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--num-blocks", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--no-prefix-cache", action="store_true")
    parser.add_argument(
        "--prefill-chunk-tokens", type=int, default=512,
        help="prompt tokens to prefill between decode steps (0 disables chunking)",
    )
    parser.add_argument(
        "--min-prefill-chunk-tokens", type=int, default=64,
        help="decode first rather than prefill a chunk shorter than this, except a "
        "prompt's last piece",
    )
    parser.add_argument(
        "--attention-backend", choices=["default", "cudnn", "paged"], default="default",
        help="attention kernel: cudnn uses cuDNN SDPA, paged our paged decode kernel "
        "(both experimental, CUDA only)",
    )
    parser.add_argument(
        "--cuda-graphs", action="store_true",
        help="replay decode steps as CUDA graphs (CUDA only; see docs/cuda-graphs.md)",
    )
    parser.add_argument(
        "--max-waiting", type=int, default=None,
        help="answer 429 once this many requests wait for admission (default: never)",
    )
    parser.add_argument(
        "--no-warm-up", dest="warm_up", action="store_false",
        help="serve at once instead of warming up first (/ready is 200 immediately)",
    )
    parser.add_argument(
        "--grammar-cache-size", type=int, default=DEFAULT_CACHE_SIZE,
        help="compiled response_format grammars kept, least recently used out",
    )
    parser.add_argument(
        "--max-schema-bytes", type=int, default=DEFAULT_MAX_SCHEMA_BYTES,
        help="400 for a response_format schema larger than this, compacted",
    )
    parser.add_argument(
        "--measure-gpu-idle", action="store_true",
        help="export GPU idle time between steps while work is pending (the overlap "
        "scheduling gate; see mini_vllm/idle.py)",
    )
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )

    import uvicorn

    engine = LLMEngine(
        args.model,
        device=args.device,
        dtype=args.dtype,
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        max_num_seqs=args.max_num_seqs,
        enable_prefix_cache=not args.no_prefix_cache,
        prefill_chunk_tokens=args.prefill_chunk_tokens or None,
        min_prefill_chunk_tokens=args.min_prefill_chunk_tokens,
        cuda_graphs=args.cuda_graphs,
        attention_backend=args.attention_backend,
        grammar_cache_size=args.grammar_cache_size,
        max_schema_bytes=args.max_schema_bytes,
    )
    engine.get_tokenizer()  # load before serving so the first request is not slow
    print(repr(engine.runner))
    app = build_app(engine, args.model, warm_up=args.warm_up, max_waiting=args.max_waiting,
                    measure_gpu_idle=args.measure_gpu_idle)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
