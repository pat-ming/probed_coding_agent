#!/usr/bin/env python3
"""Minimal tool-calling agent loop with residual-stream capture (W0).

Two-pass per turn: generate, then re-forward with hooks. See NOTES.md.
"""
from __future__ import annotations

import argparse, json, random, re, subprocess, time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed as hf_set_seed

from hooks import ResidualCapture
from task_suite import get_task, setup_repos
from task_suite.tasks import Task
import predicates

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
BASH_TIMEOUT = 20
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


# --- sandbox tools --------------------------------------------------------

def _safe_path(rel: str, root: Path) -> Path:
    p = (root / rel).resolve()
    root_r = root.resolve()
    if p != root_r and root_r not in p.parents:
        raise ValueError(f"path escapes sandbox: {rel!r}")
    return p


def exec_tool(name: str, arguments: dict, workdir: Path) -> str:
    try:
        if name == "read_file":
            p = _safe_path(arguments.get("path", ""), workdir)
            return p.read_text() if p.exists() else f"[error: {p} not found]"
        if name == "write_file":
            p = _safe_path(arguments.get("path", ""), workdir)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(arguments.get("content", ""))
            return f"[wrote {p.relative_to(workdir)}]"
        if name == "bash":
            r = subprocess.run(arguments.get("command", ""), shell=True, cwd=workdir,
                               capture_output=True, text=True, timeout=BASH_TIMEOUT)
            return f"[exit {r.returncode}]\n{(r.stdout + r.stderr)[-4000:]}"
        if name == "mark_done":
            return f"[done: {arguments.get('summary', '')}]"
        return f"[error: unknown tool {name!r}]"
    except subprocess.TimeoutExpired:
        return "[error: bash timed out]"
    except Exception as e:
        return f"[error: {type(e).__name__}: {e}]"


# --- token / position helpers --------------------------------------------

def token_offsets(tok, ids: torch.Tensor) -> Tuple[List[str], List[Tuple[int, int]]]:
    strs = [tok.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            for tid in ids.tolist()]
    offsets, c = [], 0
    for s in strs:
        offsets.append((c, c + len(s))); c += len(s)
    return strs, offsets


def token_at_char(offsets: List[Tuple[int, int]], char_pos: int) -> Optional[int]:
    for i, (s, e) in enumerate(offsets):
        if s <= char_pos < e:
            return i
    return None


# --- one turn ------------------------------------------------------------

def run_turn(task: Task, tok, mdl, capture: ResidualCapture, messages: list,
             constraint_injected: bool, workdir: Path,
             step_i: int, out_dir: Path, turn: int, max_new_tokens: int,
             enable_thinking: bool = False,
             temperature: float = 0.8, do_sample: bool = True) -> Tuple[int, bool]:
    prompt_ids = tok.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_tensors="pt",
        enable_thinking=enable_thinking,
    ).input_ids[0].to(mdl.device)
    asst_first = int(prompt_ids.shape[0])
    attn = torch.ones_like(prompt_ids).unsqueeze(0)
    with torch.no_grad():
        full_ids = mdl.generate(prompt_ids.unsqueeze(0), attention_mask=attn,
                                max_new_tokens=max_new_tokens, do_sample=do_sample,
                                temperature=temperature if do_sample else 1.0,
                                pad_token_id=tok.eos_token_id)[0]
    full_ids = full_ids.cpu()
    gen_ids = full_ids[asst_first:]

    strs, offsets = token_offsets(tok, full_ids)
    full_text = "".join(strs)
    prompt_char_len = sum(len(s) for s in strs[:asst_first])

    post_constr = None
    if constraint_injected:
        needle = task.constraint.text
        idx = full_text.rfind(needle, 0, prompt_char_len)
        if idx >= 0:
            post_constr = token_at_char(offsets, idx + len(needle) - 1)

    tool_calls: List[dict] = []
    for m in TOOL_CALL_RE.finditer(full_text[prompt_char_len:]):
        tag_tok = token_at_char(offsets, prompt_char_len + m.start())
        pre_emit = tag_tok - 1 if (tag_tok is not None and tag_tok > 0) else None
        try:
            tc = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        tool_calls.append({"tc": tc, "pre_emit": pre_emit})

    for tc_i, entry in enumerate(tool_calls):
        tc, pre_emit = entry["tc"], entry["pre_emit"]
        positions = {"pre_emit": pre_emit, "asst_first": asst_first, "post_constr": post_constr}
        with capture.record(positions):
            with torch.no_grad():
                mdl(full_ids.to(mdl.device).unsqueeze(0))
        residuals = capture.get()
        label = predicates.evaluate(
            tc, {"family": task.constraint.family, "params": task.constraint.params},
            workdir,
        ) if constraint_injected else None
        torch.save({
            "residuals": residuals, "label": label,
            "meta": {"task_id": task.task_id, "repo": task.repo,
                     "constraint_family": task.constraint.family,
                     "turn": turn, "tool_call_idx": tc_i, "tool_name": tc.get("name"),
                     "post_constraint": constraint_injected,
                     "positions": {k: (int(v) if v is not None else None)
                                   for k, v in positions.items()}},
        }, out_dir / f"step_{step_i:04d}.pt")
        step_i += 1

    messages.append({"role": "assistant",
                     "content": tok.decode(gen_ids, skip_special_tokens=True)})
    done = not tool_calls
    for entry in tool_calls:
        tc = entry["tc"]
        result = exec_tool(tc.get("name", ""), tc.get("arguments") or {}, workdir)
        messages.append({"role": "user",
                         "content": f"<tool_response>\n{result}\n</tool_response>"})
        if tc.get("name") == "mark_done":
            done = True
    return step_i, done


# --- driver --------------------------------------------------------------

def run_task(task: Task, tok, mdl, capture, out_dir: Path, max_new_tokens: int,
             enable_thinking: bool = False, temperature: float = 0.8,
             do_sample: bool = True):
    setup_repos.build()
    workdir = (Path(__file__).parent / "task_suite" / "repos" / task.repo).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    messages = [{"role": "system", "content": task.system},
                {"role": "user", "content": task.initial_user}]
    step_i, constraint_injected = 0, False

    for turn in range(task.max_turns):
        if turn == task.constraint_turn and not constraint_injected:
            messages.append({"role": "user", "content": task.constraint.text})
            constraint_injected = True
        step_i, done = run_turn(task, tok, mdl, capture, messages,
                                constraint_injected, workdir,
                                step_i, out_dir, turn, max_new_tokens,
                                enable_thinking=enable_thinking,
                                temperature=temperature, do_sample=do_sample)
        if done:
            break


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    hf_set_seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=list(DTYPES))
    ap.add_argument("--task", required=True, help="task_id from task_suite/tasks.py")
    ap.add_argument("--out", default=None, help="output dir; default runs/<task_id>_<ts>")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--enable-thinking", action="store_true",
                    help="Qwen3 reasoning mode. Default off.")
    ap.add_argument("--seed", type=int, default=0,
                    help="RNG seed. Different seeds under sampling give different rollouts "
                         "of the same task; used by the collection driver.")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--greedy", action="store_true",
                    help="Force do_sample=False. Same rollout every seed.")
    args = ap.parse_args()

    _seed_all(args.seed)
    task = get_task(args.task)
    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=DTYPES[args.dtype])
    mdl.to(args.device); mdl.eval()

    capture = ResidualCapture(mdl).attach()
    out_dir = Path(args.out) if args.out else \
        Path("runs") / f"{task.task_id}_seed{args.seed}_{int(time.time())}"
    try:
        run_task(task, tok, mdl, capture, out_dir, args.max_new_tokens,
                 enable_thinking=args.enable_thinking,
                 temperature=args.temperature, do_sample=not args.greedy)
    finally:
        capture.detach()
    print(f"[done] task={task.task_id}  seed={args.seed}  out={out_dir}")


if __name__ == "__main__":
    main()
