"""Where do two SDPA backends' greedy outputs part, and is it rounding?

Runs the same batched greedy workload as tests/test_cudnn_attention.py under each
backend (default, cudnn, math) and records every sampled step's logits. Each request's
tokens are then teacher-forced through the model in fp32 with the math backend, the
reference. At each pair of backends' first differing token, it prints the top-two
logit gap under both backends and under fp32, plus how far each backend's logits were
from fp32 on the steps before (the noise the decision has to survive).

It counts as rounding when the fp32 gap between the two candidates is smaller than
the backends' own error on that gap, and cuDNN's error is the same order as the
default backend's.

    python bench/compare_backends.py --dtype float16 --out cmp_fp16.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mini_vllm.engine import LLMEngine
from mini_vllm.model import ATTENTION_BACKENDS, Attention, set_attention_backend
from mini_vllm.request import SamplingParams

# The workload of test_real_model_cudnn_gives_the_same_greedy_tokens.
PROMPTS = ["The capital of France is", "Explain paged attention briefly.",
           "def fibonacci(n):", "List three prime numbers:"]
MAX_TOKENS = [16 + 8 * i for i in range(len(PROMPTS))]
BACKENDS = {"default": None, "cudnn": [SDPBackend.CUDNN_ATTENTION],
            "math": [SDPBackend.MATH], "paged": None}


def set_backends(engine: LLMEngine, name: str) -> None:
    """The engine's own backends by name; "math" (fp32 reference only) by hand."""
    if name in ATTENTION_BACKENDS:
        set_attention_backend(engine.runner.model, name)
        return
    for m in engine.runner.model.modules():
        if isinstance(m, Attention):
            m.sdpa_backends = BACKENDS[name]


def run_greedy(model: str, dtype: str, graphs: bool, backend: str, device: str = "cuda",
               *, prompts=PROMPTS, max_tokens=MAX_TOKENS, chat: bool = True,
               engine_kwargs: dict | None = None, stats: dict | None = None):
    """Tokens and per-step logits (float32, CPU) for each request.

    engine_kwargs override the engine's settings (a small num_blocks forces preemption,
    for instance); stats, if given, receives the scheduler's preemption and prefix-cache
    counts so a test can check it exercised what it meant to.
    """
    kwargs = {"num_blocks": 256, **(engine_kwargs or {})}
    engine = LLMEngine(model, device=device, dtype=dtype, cuda_graphs=graphs, **kwargs)
    set_backends(engine, backend)
    texts = prompts
    prompts = {f"r{i}": engine.encode(p, chat=chat) for i, p in enumerate(texts)}
    for (rid, ids), n in zip(prompts.items(), max_tokens):
        engine.add_request(rid, ids, SamplingParams(temperature=0.0, max_tokens=n))

    scheduled_ref = {}
    schedule = engine.scheduler.schedule

    def recording_schedule():
        scheduled_ref["s"] = schedule()
        return scheduled_ref["s"]

    sampler = engine.sampler
    logits_log: dict[str, list[torch.Tensor]] = {rid: [] for rid in prompts}

    def recording_sampler(logits, params, gens, **kwargs):
        # kwargs: whatever else the engine passes (token_mask, for structured output).
        for r, row in zip(scheduled_ref["s"].requests, logits):
            logits_log[r.request_id].append(row.float().cpu())
        return sampler(logits, params, gens, **kwargs)

    engine.scheduler.schedule = recording_schedule
    engine.sampler = recording_sampler
    tokens: dict[str, list[int]] = {rid: [] for rid in prompts}
    while engine.has_unfinished_requests():
        for o in engine.step():
            tokens[o.request_id].extend(o.new_token_ids)
    if stats is not None:
        stats["preemptions"] = engine.scheduler.num_preemptions
        stats["cached_tokens"] = engine.scheduler.num_cached_tokens
    del engine
    if device == "cuda":
        torch.cuda.empty_cache()
    return prompts, tokens, logits_log


def fp32_reference(model: str, prompts, tokens, device: str = "cuda") -> dict[str, torch.Tensor]:
    """Teacher-forced fp32 logits, math backend: row t predicts generated token t."""
    engine = LLMEngine(model, device=device, dtype="float32", num_blocks=256)
    set_backends(engine, "math")
    runner, bs = engine.runner, engine.runner.cache.block_size
    out = {}
    for rid, prompt in prompts.items():
        seq = prompt + tokens[rid][:-1]
        runner.reset()
        table = list(range(-(-len(seq) // bs)))
        logits = runner.execute([seq], [0], [table], last_token_only=False)[0]
        out[rid] = logits[len(prompt) - 1:].float().cpu()
    del engine
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def teacher_forced(model: str, dtype: str, graphs: bool, backend: str, prompts, tokens,
                   device: str = "cuda") -> dict[str, torch.Tensor]:
    """Logits along fixed tokens, run as the engine runs them: each prompt's prefill,
    then decode steps batched over every request that still has a token to feed.

    Row t of a request's result predicts tokens[rid][t]. Because every backend is fed the
    same tokens, their logits are comparable at every step, even past a greedy split.
    """
    engine = LLMEngine(model, device=device, dtype=dtype, num_blocks=256, cuda_graphs=graphs)
    set_backends(engine, backend)
    runner, bs = engine.runner, engine.runner.cache.block_size
    tables, next_block = {}, 0
    for rid, prompt in prompts.items():
        n = -(-(len(prompt) + len(tokens[rid])) // bs)
        tables[rid] = list(range(next_block, next_block + n))
        next_block += n
    cover = lambda rid, length: tables[rid][: -(-length // bs)]
    rows = {rid: [] for rid in prompts}
    for rid, prompt in prompts.items():
        rows[rid].append(runner.execute([prompt], [0], [cover(rid, len(prompt))])[0, -1])
    for step in range(1, max(len(t) for t in tokens.values())):
        live = [rid for rid in prompts if step < len(tokens[rid])]
        starts = [len(prompts[rid]) + step - 1 for rid in live]
        out = runner.execute([[tokens[rid][step - 1]] for rid in live], starts,
                             [cover(rid, start + 1) for rid, start in zip(live, starts)])
        for rid, row in zip(live, out[:, -1]):
            rows[rid].append(row)
    result = {rid: torch.stack(r).float().cpu() for rid, r in rows.items()}
    del engine
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


def max_logit_error(got: dict[str, torch.Tensor], ref: dict[str, torch.Tensor]) -> float:
    return max(float((got[rid] - ref[rid]).abs().max()) for rid in ref)


def first_difference(a: list[int], b: list[int]) -> int | None:
    for t, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return t
    return None if len(a) == len(b) else min(len(a), len(b))


# How far apart two backends may rank their picks where their greedy tokens first part.
# Exact greedy equality failed for cuDNN only at near ties: fp32 put the two candidates
# 0.0012 and 0.009 apart while every backend's error on that gap, the default's
# included, reached 0.043 (fp16) and 0.25 (bf16) on the L4. See NOTES.md.
TIE = {"float16": 0.0625, "bfloat16": 0.25}


def assert_same_up_to_near_tie(tok_a, log_a, tok_b, log_b, tie: float, names=("a", "b")):
    """Same greedy tokens, except that at the first token where a request's two runs
    differ, both must rank the two picks as a near tie: each pick in each run's top two,
    within ``tie`` of each other. Later tokens follow different prefixes and are not
    compared. Returns how many requests split, for reporting."""
    assert tok_a.keys() == tok_b.keys()
    splits = 0
    for rid in tok_a:
        t = first_difference(tok_a[rid], tok_b[rid])
        if t is None:
            continue
        assert t < min(len(tok_a[rid]), len(tok_b[rid])), f"{rid}: lengths differ"
        splits += 1
        a, b = tok_a[rid][t], tok_b[rid][t]
        for name, row in ((names[0], log_a[rid][t]), (names[1], log_b[rid][t])):
            top = set(row.topk(2).indices.tolist())
            assert {a, b} <= top, f"{rid} step {t}: {name}'s top two {top} miss {a}/{b}"
            gap = abs(float(row[a] - row[b]))
            assert gap <= tie, f"{rid} step {t}: {name} gap {gap} > {tie}"
    return splits


def top2(row: torch.Tensor):
    v, i = row.topk(2)
    return {"top1": int(i[0]), "top2": int(i[1]), "gap": float(v[0] - v[1])}


def _at(row: torch.Tensor, c1: int, c2: int) -> dict:
    entry = top2(row)
    entry["pick"] = int(row.argmax())
    entry["cand_gap"] = float(row[c1] - row[c2])
    return entry


def analyse(prompts, runs, refs, tok):
    """One entry per pair of backends whose greedy tokens part, at that pair's first split.

    refs[b] is the fp32 reference teacher-forced along backend b's tokens, so at a split
    of a and b (which share their prefix) refs[a] is the fp32 answer for that prefix.
    """
    report = {"tokens": {b: runs[b][0] for b in runs}, "divergences": []}
    names = list(runs)
    for rid in prompts:
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                t = first_difference(runs[a][0][rid], runs[b][0][rid])
                if t is None or t >= min(len(runs[a][0][rid]), len(runs[b][0][rid])):
                    continue
                ref = refs[a][rid]
                c1, c2 = runs[a][0][rid][t], runs[b][0][rid][t]
                at_t = {"fp32": _at(ref[t], c1, c2)}
                for name in (a, b):
                    entry = _at(runs[name][1][rid][t], c1, c2)
                    rows = torch.stack(runs[name][1][rid][: t + 1])
                    err = (rows - ref[: t + 1]).abs()
                    gap_err = (rows[:, c1] - rows[:, c2]) - (ref[: t + 1, c1] - ref[: t + 1, c2])
                    entry["max_abs_err_before"] = float(err.max())
                    entry["max_cand_gap_err_before"] = float(gap_err.abs().max())
                    entry["cand_gap_err_at_t"] = abs(entry["cand_gap"] - at_t["fp32"]["cand_gap"])
                    at_t[name] = entry
                report["divergences"].append({
                    "request": rid, "pair": f"{a}-vs-{b}", "step": t,
                    "candidates": {str(c1): tok.decode([c1]), str(c2): tok.decode([c2])},
                    "picks": {a: c1, b: c2, "fp32": at_t["fp32"]["pick"]},
                    "at_step": at_t,
                    "prefix": tok.decode(runs[a][0][rid][:t]),
                })
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    p.add_argument("--graphs", default="both", choices=["off", "on", "both"])
    p.add_argument("--backends", default="default,cudnn,math",
                   help="comma-separated subset of " + ",".join(BACKENDS))
    p.add_argument("--device", default="cuda", help="cpu runs only default,math (smoke test)")
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    from transformers import AutoTokenizer

    from mini_vllm.model import resolve_model_path

    tok = AutoTokenizer.from_pretrained(resolve_model_path(args.model))
    modes = {"off": [False], "on": [True], "both": [False, True]}[args.graphs]
    backends = args.backends.split(",")
    on_cuda = args.device == "cuda"
    results = {"device": torch.cuda.get_device_name() if on_cuda else args.device,
               "torch": torch.__version__, "cudnn": torch.backends.cudnn.version(),
               "dtype": args.dtype, "backends": backends, "configs": {}}
    for graphs in modes:
        runs = {}
        for b in backends:
            prompts, tokens, logits = run_greedy(args.model, args.dtype, graphs, b, args.device)
            runs[b] = (tokens, logits)
        refs = {b: fp32_reference(args.model, prompts, runs[b][0], args.device) for b in runs}
        key = f"graphs={'on' if graphs else 'off'}"
        results["configs"][key] = analyse(prompts, runs, refs, tok)
        # Teacher-forced along the fp32 math backend's own greedy tokens.
        _, fp32_tokens, _ = run_greedy(args.model, "float32", False, "math", args.device)
        ref = fp32_reference(args.model, prompts, fp32_tokens, args.device)
        errors = {b: max_logit_error(teacher_forced(args.model, args.dtype, graphs, b,
                                                    prompts, fp32_tokens, args.device), ref)
                  for b in backends}
        results["configs"][key]["teacher_forced_max_abs_err"] = errors
        print(f"\n== {args.dtype} {key} on {results['device']} ==")
        print("teacher-forced max |logit - fp32| over all steps: "
              + ", ".join(f"{b} {e:.4f}" for b, e in errors.items()))
        for d in results["configs"][key]["divergences"]:
            print(f"{d['request']} {d['pair']}: first split at step {d['step']}")
            print(f"  prefix ...{d['prefix'][-60:]!r}")
            print(f"  candidates {d['candidates']}  picks {d['picks']}")
            for b, e in d["at_step"].items():
                extra = ("" if b == "fp32" else
                         f"  |err| max {e['max_abs_err_before']:.4f}"
                         f"  cand-gap err max {e['max_cand_gap_err_before']:.4f}"
                         f" (at t {e['cand_gap_err_at_t']:.4f})")
                print(f"  {b:8s} top1 {e['top1']:>6} top2 {e['top2']:>6} gap {e['gap']:.4f}"
                      f"  cand gap {e['cand_gap']:+.4f}{extra}")
    if args.out:
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
