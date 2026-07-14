#!/usr/bin/env python3
"""Collect residuals across all TASKS x N seeds.

Single model load, single ResidualCapture attach. Iterates tasks x seeds
sequentially and calls run_task per combo, writing to
    runs/<task_id>_seed<s>/step_XXXX.pt

Skips (task, seed) combos whose out_dir already exists (resumable).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent_loop import DTYPES, _seed_all, run_task
from hooks import ResidualCapture
from task_suite import TASKS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="float16", choices=list(DTYPES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.8)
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

    t_start = time.time()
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
            print(f"[{i+1:>3}/{len(combos)}] {task.task_id} seed={seed}  "
                  f"{n_steps} steps in {dt:.1f}s  "
                  f"(elapsed {elapsed/60:.1f}m, ETA {eta/60:.1f}m)",
                  flush=True)
    finally:
        capture.detach()

    total = time.time() - t_start
    all_steps = sum(1 for _ in runs_dir.rglob("step_*.pt"))
    print(f"[collect] done in {total/60:.1f}m. total steps on disk: {all_steps}")


if __name__ == "__main__":
    main()
