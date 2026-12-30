"""Continuous batching.

The scheduling decision is remade every iteration rather than once per batch. A request
that finishes at step 40 frees its slot at step 40, and a request that arrives at step 41
joins the very next forward pass -- it does not wait for the rest of the batch to drain.
That is the entire idea, and it is where almost all of the throughput comes from.

Each step is either one prefill chunk or a decode over every request that is past its
prefill. Long prompts are cut into chunks, with decode steps in between, so one prompt
cannot stall everybody else. Batched prefill is not implemented; see the README.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from mini_vllm.cache import PagedKVCache, PrefixCache
from mini_vllm.request import Request, RequestStatus


@dataclass
class SchedulerOutput:
    requests: list[Request]
    is_prefill: bool
    preempted: list[Request] = field(default_factory=list)
    num_prefill_tokens: int = 0  # length of this step's chunk, when is_prefill

    def __bool__(self) -> bool:
        return bool(self.requests)


class Scheduler:
    def __init__(
        self,
        cache: PagedKVCache,
        max_num_seqs: int = 32,
        static_batching: bool = False,
        enable_prefix_cache: bool = True,
        max_consecutive_prefills: int = 4,
        max_seq_len: int | None = None,
        prefill_chunk_tokens: int | None = 512,
        min_prefill_chunk_tokens: int = 64,
    ) -> None:
        self.cache = cache
        self.block_size = cache.block_size
        self.max_num_seqs = max_num_seqs
        if max_consecutive_prefills < 1:
            raise ValueError("max_consecutive_prefills must be >= 1")
        # Bounds how long a burst of arrivals can hold up the running requests.
        self.max_consecutive_prefills = max_consecutive_prefills
        self._consecutive_prefills = 0
        if prefill_chunk_tokens is not None and prefill_chunk_tokens < 1:
            raise ValueError("prefill_chunk_tokens must be >= 1 or None")
        # Token budget for prefill between two decode steps. None disables chunking.
        self.prefill_chunk_tokens = prefill_chunk_tokens
        self._prefilled_tokens = 0
        if min_prefill_chunk_tokens < 1:
            raise ValueError("min_prefill_chunk_tokens must be >= 1")
        # Smallest chunk worth a forward pass. A chunk pays for a full pass over the
        # weights whatever its length, so a few-token chunk cut from the budget's leftover
        # costs nearly a full step for almost no work. Below this the scheduler decodes
        # first (or, with nothing to decode, starts a fresh budget). A prompt's final
        # remainder may still be shorter: there is nothing left to wait for.
        self.min_prefill_chunk_tokens = min_prefill_chunk_tokens
        # The admitted request whose prompt is only partly in the cache, if any.
        self._prefilling: Request | None = None
        # Longest KV sequence one request can ever hold, even with the pool to itself.
        self.max_seq_len = min(cache.capacity_tokens, max_seq_len or cache.capacity_tokens)
        self.prefix_cache = (
            PrefixCache(cache.allocator, cache.block_size) if enable_prefix_cache else None
        )
        self.num_cached_tokens = 0
        # Ablation switch. Static batching fills a wave up to max_num_seqs, locks it
        # once decoding starts, and admits nothing more until every member has
        # finished -- which is what HuggingFace generate() does with a padded batch.
        # (An earlier version blocked admission as soon as anything was running at all.
        # Because a prefill step samples a token, that locked the wave after the first
        # request and degenerated into running one request at a time -- a strawman, not
        # a baseline.)
        self.static_batching = static_batching
        self._wave_open = True

        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.block_tables: dict[str, list[int]] = {}
        self.num_preemptions = 0

    def validate_prompt(self, num_prompt_tokens: int) -> None:
        """Reject a prompt that could never be admitted and would block the queue."""
        if num_prompt_tokens > self.max_seq_len:
            raise ValueError(
                f"prompt has {num_prompt_tokens} tokens, "
                f"but this server can hold at most {self.max_seq_len}"
            )

    def add(self, request: Request) -> None:
        self.validate_prompt(request.num_prompt_tokens)
        # The last sampled token is never written to the cache, hence the +1. Capped on
        # the request, not on SamplingParams, which callers may share between requests.
        request.max_output_tokens = self.max_seq_len - request.num_prompt_tokens + 1
        self.waiting.append(request)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def abort(self, request_id: str) -> None:
        for req in list(self.running):
            if req.request_id == request_id:
                req.status = RequestStatus.FINISHED_ABORTED
                self.finish(req)
        self.waiting = deque(r for r in self.waiting if r.request_id != request_id)

    def finish(self, request: Request) -> None:
        if request is self._prefilling:
            self._prefilling = None
        if request in self.running:
            self.running.remove(request)
        blocks = self.block_tables.pop(request.request_id, [])
        # Blocks published to the prefix cache carry an extra reference, so freeing here
        # returns only the request's own claim and leaves the cached prefix intact.
        self.cache.allocator.free(blocks)

    def register_prefix(self, request: Request) -> None:
        """Publish a completed prefill so the next request with this prefix reuses it."""
        if self.prefix_cache is None:
            return
        table = self.block_tables.get(request.request_id)
        if table:
            self.prefix_cache.register(request.token_ids[: request.num_computed_tokens], table)

    def schedule(self) -> SchedulerOutput:
        if self.static_batching and not self.running:
            self._wave_open = True  # previous wave drained; a new one may form

        # Static batching is exempt: it has to fill its wave before the first decode.
        budget = self.prefill_chunk_tokens
        owes_decode = (
            not self.static_batching
            and bool(self._decodable())
            and (
                self._consecutive_prefills >= self.max_consecutive_prefills
                or (budget is not None and self._budget_left() < self._min_chunk())
            )
        )
        if not owes_decode:
            # Finish the prompt in progress before admitting another one.
            request = self._prefilling or self._try_admit()
            if request is not None:
                return self._prefill_step(request)

        preempted = self._make_room()
        decodable = self._decodable()
        if not decodable:
            return SchedulerOutput([], is_prefill=False, preempted=preempted)
        self._consecutive_prefills = 0
        self._prefilled_tokens = 0
        # First decode of the wave seals it: under static batching nothing joins from
        # here until the whole batch has finished.
        self._wave_open = False
        return SchedulerOutput(decodable, is_prefill=False, preempted=preempted)

    # -- internals -----------------------------------------------------------------

    def _decodable(self) -> list[Request]:
        return [r for r in self.running if r is not self._prefilling]

    def _budget_left(self) -> int:
        return self.prefill_chunk_tokens - self._prefilled_tokens

    def _min_chunk(self) -> int:
        # A budget smaller than the minimum is the whole budget.
        return min(self.min_prefill_chunk_tokens, self.prefill_chunk_tokens)

    def _prefill_step(self, request: Request) -> SchedulerOutput:
        remaining = request.num_uncomputed_tokens
        chunk = remaining
        if self.prefill_chunk_tokens is not None:
            if self._budget_left() < self._min_chunk():
                # Reached only when no decode is owed, i.e. nothing can decode (or
                # static batching): a decode would not reset the budget, so reset it
                # here rather than run a tiny chunk.
                self._prefilled_tokens = 0
            chunk = min(remaining, self._budget_left())
        self._consecutive_prefills += 1
        self._prefilled_tokens += chunk
        self._prefilling = request if chunk < remaining else None
        return SchedulerOutput([request], is_prefill=True, num_prefill_tokens=chunk)

    def _try_admit(self) -> Request | None:
        if not self.waiting:
            return None
        if self.static_batching and not self._wave_open:
            return None
        if len(self.running) >= self.max_num_seqs:
            return None

        req = self.waiting[0]
        matched = self._match_prefix(req)
        needed = self._blocks_for(req.num_tokens) - len(matched)
        if not self._reserve(needed):
            self.cache.allocator.free(matched)  # give the prefix references back
            return None

        self.waiting.popleft()
        # Counted on admission only, so a blocked request is not recounted every step.
        if self.prefix_cache is not None:
            self.prefix_cache.record(bool(matched))
        self.block_tables[req.request_id] = matched + self.cache.allocator.allocate(needed)
        req.num_computed_tokens = len(matched) * self.block_size
        self.num_cached_tokens += req.num_computed_tokens
        req.status = RequestStatus.RUNNING
        self.running.append(req)
        return req

    def _match_prefix(self, request: Request) -> list[int]:
        if self.prefix_cache is None:
            return []
        matched = self.prefix_cache.match(request.token_ids, record=False)
        # Always leave at least one token to recompute: a forward pass over zero tokens
        # produces no logits, so there would be nothing to sample from.
        limit = (request.num_tokens - 1) // self.block_size
        if len(matched) > limit:
            self.cache.allocator.free(matched[limit:])
            matched = matched[:limit]
        return matched

    def _reserve(self, num_blocks: int) -> bool:
        """Make room for ``num_blocks``, evicting unreferenced cached prefixes first."""
        if self.cache.allocator.can_allocate(num_blocks):
            return True
        if self.prefix_cache is None:
            return False
        shortfall = num_blocks - self.cache.allocator.num_free
        self.prefix_cache.evict(shortfall)
        return self.cache.allocator.can_allocate(num_blocks)

    def _make_room(self) -> list[Request]:
        """Grow every running request's block table by one token's worth of space.

        When the pool is exhausted, evict the newest request and recompute it later.
        Newest-first keeps older requests moving, so latency stays bounded for the
        requests that have already waited longest. Recompute rather than swap-to-CPU:
        re-running a prefill is usually cheaper than a round trip over PCIe, and it is a
        great deal less code.
        """
        preempted: list[Request] = []
        i = 0
        while i < len(self.running):
            req = self.running[i]
            if self._ensure_capacity(req):
                i += 1
                continue
            victim = self.running.pop()
            self._preempt(victim)
            preempted.append(victim)
        return preempted

    def _ensure_capacity(self, request: Request) -> bool:
        table = self.block_tables[request.request_id]
        needed = self._blocks_for(request.num_tokens)
        if needed <= len(table):
            return True
        extra = needed - len(table)
        if not self._reserve(extra):
            return False
        table.extend(self.cache.allocator.allocate(extra))
        return True

    def _preempt(self, request: Request) -> None:
        self.cache.allocator.free(self.block_tables.pop(request.request_id, []))
        if request is self._prefilling:
            self._prefilling = None
        request.num_computed_tokens = 0  # everything must be recomputed
        request.status = RequestStatus.PREEMPTED
        self.waiting.appendleft(request)
        self.num_preemptions += 1

    def _blocks_for(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size
