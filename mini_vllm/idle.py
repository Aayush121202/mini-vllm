"""GPU idle time between engine steps while work is pending: the gate for overlap
scheduling.

Overlap scheduling would prepare step N+1 on the host while the GPU still runs step N.
What it can save is the time the GPU stream sits empty between two steps, while the
host turns step N's results around: syncing the sampled ids, appending tokens and
checking stops, handing outputs to the server, applying new requests, scheduling, and
building step N+1's inputs. This meter measures exactly that gap, on the GPU's own
clock.

Three marks per step, recorded on the stream (CUDA events; ``time.perf_counter`` on
other devices, where they only approximate the GPU):

    launch   just before the step's first GPU work (after scheduling and batch building)
    forward  after the forward pass has been queued
    done     after the step's last GPU work: sampling, or the forward of a prefill chunk
             that samples nothing

    busy(N) = done(N) - launch(N)       includes sampling: it is GPU work, never idle
    gap(N)  = launch(N+1) - done(N)     nothing queued on the stream

A gap counts as **idle** only if work was pending throughout it: every step boundary in
it found unfinished requests. A gap after a step that left the engine with nothing to do
is **no-work** time (waiting for arrivals); it is reported and never counted as idle.
Steps that ran any constrained (``response_format``) request are excluded, with the gaps
on either side, since the gate is decided on unconstrained traffic only.

    idle fraction = sum(idle gaps) / (sum(busy) + sum(idle gaps))

Not counted as idle: bubbles inside a step's busy window (eager kernel launches slower
than the kernels), which CUDA graphs address, not overlap.
"""

from __future__ import annotations

import statistics
import time
from collections import deque
from dataclasses import dataclass, field

import torch

# Overlap scheduling is worth building only if the GPU is idle this much of the time.
GATE_IDLE_FRACTION = 0.10
MAX_KEPT_GAPS = 200_000


@dataclass
class _Step:
    launch: object
    forward: object = None
    done: object = None
    constrained: bool = False
    pending: bool = True  # every step boundary since `done` found unfinished requests
    counted: bool = False  # busy time added to the totals


@dataclass
class IdleTotals:
    steps: int = 0
    busy_s: float = 0.0
    sampling_s: float = 0.0  # inside busy: forward queued -> step done
    idle_s: float = 0.0
    idle_gaps: int = 0
    no_work_s: float = 0.0
    no_work_gaps: int = 0
    constrained_steps: int = 0
    excluded_gap_s: float = 0.0  # gaps next to a constrained step
    gaps_ms: list[float] = field(default_factory=list, repr=False)

    @property
    def idle_fraction(self) -> float:
        total = self.busy_s + self.idle_s
        return self.idle_s / total if total else float("nan")

    def summary(self) -> dict:
        gaps = sorted(self.gaps_ms)

        def pct(q):
            return gaps[min(len(gaps) - 1, int(q / 100 * len(gaps)))] if gaps else float("nan")

        return {
            "steps": self.steps, "busy_s": self.busy_s, "sampling_s": self.sampling_s,
            "idle_s": self.idle_s, "idle_gaps": self.idle_gaps,
            "no_work_s": self.no_work_s, "no_work_gaps": self.no_work_gaps,
            "constrained_steps": self.constrained_steps, "excluded_gap_s": self.excluded_gap_s,
            "idle_fraction": self.idle_fraction,
            "idle_gap_ms_p50": statistics.median(gaps) if gaps else float("nan"),
            "idle_gap_ms_p99": pct(99),
            "gate_threshold": GATE_IDLE_FRACTION,
            "gate_passes": self.constrained_steps == 0 and self.idle_fraction >= GATE_IDLE_FRACTION,
        }


class GpuIdleMeter:
    """Attach as ``engine.idle_meter``. Reading never blocks the stream: ``poll()``
    resolves only steps the GPU has passed; ``totals(sync=True)`` waits for the rest."""

    def __init__(self, device: torch.device) -> None:
        self.cuda = device.type == "cuda"
        self._open: _Step | None = None
        self._steps: deque[_Step] = deque()  # finished, not yet resolved
        self.totals_so_far = IdleTotals()

    def _mark(self):
        if self.cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return time.perf_counter()

    def _elapsed_s(self, a, b) -> float:
        return a.elapsed_time(b) / 1000 if self.cuda else b - a

    def _reached(self, mark) -> bool:
        return mark.query() if self.cuda else True

    # ---------------------------------------------------------------- engine hooks

    def launch(self) -> None:
        if self._open is not None:
            # The last step never finished (it raised): drop it, and do not count the
            # gap before it.
            self._open = None
            if self._steps:
                self._steps[-1].pending = False
        self._open = _Step(self._mark())

    def forward(self) -> None:
        if self._open is not None:
            self._open.forward = self._mark()

    def done(self, constrained: bool) -> None:
        step, self._open = self._open, None
        if step is None:
            return
        step.done, step.constrained = self._mark(), constrained
        self._steps.append(step)

    def boundary(self, pending: bool) -> None:
        """End of an engine step (one that ran GPU work or not): is work still pending?"""
        if self._steps and not pending:
            self._steps[-1].pending = False

    # ---------------------------------------------------------------- reading

    def poll(self) -> IdleTotals:
        """Count every step the GPU has finished, and every gap it has passed. The last
        step stays queued until the next one launches, since its gap is still open."""
        for step in self._steps:  # stream order: stop at the first unfinished step
            if step.counted:
                continue
            if not self._reached(step.done):
                break
            self._count_busy(step)
        while (len(self._steps) >= 2 and self._steps[0].counted
               and self._reached(self._steps[1].launch)):
            self._count_gap(self._steps.popleft(), self._steps[0])
        return self.totals_so_far

    def totals(self, sync: bool = True) -> IdleTotals:
        if sync and self.cuda:
            torch.cuda.synchronize()
        return self.poll()

    def _count_busy(self, step: _Step) -> None:
        step.counted = True
        t = self.totals_so_far
        if step.constrained:
            t.constrained_steps += 1
            return
        t.steps += 1
        t.busy_s += self._elapsed_s(step.launch, step.done)
        if step.forward is not None:
            t.sampling_s += self._elapsed_s(step.forward, step.done)

    def _count_gap(self, step: _Step, following: _Step) -> None:
        t = self.totals_so_far
        gap = self._elapsed_s(step.done, following.launch)
        if not step.pending:
            t.no_work_s += gap
            t.no_work_gaps += 1
        elif step.constrained or following.constrained:
            t.excluded_gap_s += gap
        else:
            t.idle_s += gap
            t.idle_gaps += 1
            if len(t.gaps_ms) < MAX_KEPT_GAPS:
                t.gaps_ms.append(gap * 1000)
