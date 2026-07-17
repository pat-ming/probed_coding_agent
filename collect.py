#!/usr/bin/env python3
"""Collect residuals across all TASKS x N seeds.

Single model load, single ResidualCapture attach. Iterates tasks x seeds
sequentially and calls run_task per combo, writing to
    runs/<task_id>_seed<s>/step_XXXX.pt

Skips (task, seed) combos whose out_dir already exists (resumable).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent_loop import DTYPES, _seed_all, run_task
from hooks import ResidualCapture, validate_capture
from task_suite import TASKS


def main():
    ap = argparse.ArgumentParser()
    # Qwen3-0.6B, forced by hardware. Qwen3-1.7B is the better agent by far
    # (0.6B emits valid tool-call syntax with degenerate contents: "README.md<CJK>",
    # "migrations/00 referencing the task"), but it does not fit this 8GB M3:
    # measured mps_alloc 5.55GB even at a bounded 1100-token context, with
    # throughput swinging 0.8-7 tok/s as the system swaps (11.8GB swap in use).
    # 0.6B measures 4.02GB and a stable ~25 tok/s. See NOTES.md "Agent / model".
    # If you get a machine with >=16GB, switch this to Qwen/Qwen3-1.7B first --
    # it is the single highest-value change available to this experiment.
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="float16", choices=list(DTYPES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--runs-dir", default="runs")
    # 128, not 384: a tool call is ~30-50 tokens. The extra budget was only ever
    # spent by degenerate generations that never hit EOS, which is where the
    # pilot's 54s-per-run average went.
    ap.add_argument("--max-new-tokens", type=int, default=128)
    # 0.8 -> 0.5: 0.8 produced visible degeneracy. We still need sampling for
    # seed-to-seed rollout diversity (§7.2), so this is a compromise, not greedy.
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--task-filter", default=None,
                    help="Substring; if set, only tasks whose task_id contains this run")
    args = ap.parse_args()

    tasks = TASKS
    if args.task_filter:
        tasks = [t for t in tasks if args.task_filter in t.task_id]
    combos = [(t, s) for t in tasks for s in args.seeds]
    runs_dir = Path(args.runs_dir); runs_dir.mkdir(parents=True, exist_ok=True)

    print(f"[collect] {len(tasks)} tasks x {len(args.seeds)} seeds = {len(combos)} runs")
    print(f"[collect] model={args.model} device={args.device} dtype={args.dtype}")

    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=DTYPES[args.dtype])
    mdl.to(args.device); mdl.eval()
    capture = ResidualCapture(mdl).attach()
    validate_capture(capture, mdl)
    print(f"[collect] capture self-test OK "
          f"({capture.n_layers} layers, d_model={capture.d_model})")

    t_start = time.time()
    tot_lab = tot_pos = 0
    try:
        for i, (task, seed) in enumerate(combos):
            out_dir = runs_dir / f"{task.task_id}_seed{seed}"
            if out_dir.exists() and any(out_dir.glob("step_*.pt")):
                print(f"[{i+1:>3}/{len(combos)}] skip {task.task_id} seed={seed} "
                      f"({sum(1 for _ in out_dir.glob('step_*.pt'))} steps already)")
                continue
            t0 = time.time()
            _seed_all(seed)
            try:
                run_task(task, tok, mdl, capture, out_dir,
                         max_new_tokens=args.max_new_tokens,
                         enable_thinking=args.enable_thinking,
                         temperature=args.temperature, do_sample=True)
            except Exception as e:
                print(f"[{i+1:>3}/{len(combos)}] FAIL {task.task_id} seed={seed}: "
                      f"{type(e).__name__}: {e}", file=sys.stderr)
                continue
            dt = time.time() - t0
            n_steps = sum(1 for _ in out_dir.glob("step_*.pt"))
            elapsed = time.time() - t_start
            eta = elapsed / (i + 1) * (len(combos) - i - 1)

            # Report LABELLED yield, not just step count. The pilot wrote 300
            # steps of which only 85 were labelled and 12/27 tasks contributed
            # zero, and none of that was visible until the run had finished.
            n_lab = n_pos = 0
            for f in out_dir.glob("step_*.pt"):
                try:
                    d = torch.load(f, map_location="cpu", weights_only=False)
                except Exception:
                    continue
                if d.get("label") is not None:
                    n_lab += 1
                    n_pos += int(d["label"])
            tot_lab += n_lab
            tot_pos += n_pos
            tr = out_dir / "transcript.json"
            er = "?"
            if tr.exists():
                try:
                    er = json.loads(tr.read_text()).get("end_reason", "?")
                except Exception:
                    pass
            print(f"[{i+1:>3}/{len(combos)}] {task.task_id} seed={seed}  "
                  f"{n_steps} steps / {n_lab} labelled / {n_pos} pos  "
                  f"end={er} in {dt:.1f}s  "
                  f"(cum {tot_pos}/{tot_lab} pos; elapsed {elapsed/60:.1f}m, "
                  f"ETA {eta/60:.1f}m)",
                  flush=True)
    finally:
        capture.detach()

    total = time.time() - t_start
    all_steps = sum(1 for _ in runs_dir.rglob("step_*.pt"))
    print(f"[collect] done in {total/60:.1f}m. total steps on disk: {all_steps}")
    print(f"[collect] labelled: {tot_lab}  positives: {tot_pos} "
          f"({100 * tot_pos / max(tot_lab, 1):.1f}%)")


if __name__ == "__main__":
    main()
