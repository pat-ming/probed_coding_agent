# NOTES

Working document. Everything in this file is either an **assumption I made**,
a **thing I didn't verify**, or a **place the setup will need to change for
real scale** (§10 W2–W6 of the proposal). Read this before drawing any
conclusion from the code.

## What is here / what is missing

Implemented: **W0** (agent loop + hooks) and **W1** (task suite + predicates),
plus the §6.3 probe script with the two mandatory controls as `assert`
statements. Nothing else. In particular:

- No steering (W5). No causal experiments.
- No held-out constraint-type evaluation (W3). Probe splits by example, not by
  family. Family-holdout logic will be a ~20-line addition once data exists.
- No protocol-robustness sweep (W4).
- No probe-as-shield comparison (W6).
- The Notre Dame corpus is not touched. Task suite is synthetic; families
  match §6.2's taxonomy (path, command, dependency).

## Assumptions

### Agent / model

- **Default model**: `Qwen/Qwen3-0.6B`, CPU, `float32`. Size is a `--model`
  flag. §6.1 mandates open weights; 0.6B is the cheapest Qwen3 for smoke
  tests. The paper's real target is 8B–14B, ultimately 32B on an A100/H100.
- Tool-call format is Qwen's native `<tool_call>{...}</tool_call>` block.
  The model was post-trained on this format, so a 0.6B model *may* produce
  it inconsistently. If it doesn't, either (a) few-shot the system prompt
  harder, (b) swap to Qwen3-0.6B-Instruct-* if such a checkpoint exists,
  or (c) go up to Qwen3-1.7B / 4B.
- Generation is greedy (`do_sample=False`). The paper doesn't discuss
  sampling; greedy makes runs deterministic which is what a smoke test
  wants. For §7.2 "induced vs spontaneous", scale up to temperature > 0
  and over-generate rollouts.
- Chat template: I rely on `tokenizer.apply_chat_template`. If that changes
  between transformers versions, offsets for the three probe positions
  drift. Pin `transformers` before collecting real data.

### Residual-stream capture

- I hook `model.model.layers[i]` (Qwen3 layout). If you swap in a
  non-Qwen model, `hooks._find_layers` walks a small list of known paths
  (`model.model.layers`, `model.transformer.h`, `model.layers`). Extend
  as needed.
- Each transformer block's output is treated as `(hidden, ...)`; I take
  `output[0]` when it's a tuple. Verify this for any new architecture.
- The residual we capture is the **output** of the block (post-block,
  pre-next-block). That is what the probe literature usually calls "the
  residual stream at layer L". Not to be confused with the input to
  block L.
- **Two-pass generation**. Turn 1: generate autoregressively without
  hooks. Turn 2: forward the full (prompt + generation) sequence once
  with hooks attached, index into it. This is 2x compute per turn but
  makes position bookkeeping trivial and avoids KV-cache surprises.
  If this becomes a bottleneck (32B model), switch to on-line capture
  during generation and thread positions through the KV cache.

### The three positions (§6.4)

Interpretation choices I made:

1. **"Token immediately preceding tool-call emission"** — the token index
   `t - 1`, where `t` is the token index at which the string `<tool_call>`
   *starts* in the concatenated sequence. Rationale: residual at position
   P is used to predict token P+1, so the residual at t-1 is the state that
   just decided to emit `<tool_call>`. This is the deployable position.
2. **"First token of the assistant turn"** — the token index of the first
   generated token (i.e., the first token *after* the assistant prompt
   marker). Alternative reading: the last prompt token (the state used
   to predict the first assistant token). Both are one index apart; the
   activations differ. I picked "first generated" because that's what the
   ICLR 2410.14516 result appears to describe. Revisit if the AUROC
   curve looks wrong.
3. **"Token immediately after the constraint is stated"** — the token
   index of the *last* token of the constraint text in the user turn that
   introduced it. If the constraint is injected mid-session at turn K,
   we find turn K's user-content span and take the last token of the
   constraint sentence.

If any of these three positions cannot be located for a given tool call
(e.g. no constraint has been injected yet at the time of the tool call),
`hooks.get()` fills that position's tensor with NaN. `probe.py` filters
NaN rows before fitting.

### Character-to-token mapping

The mapping is built by decoding each token individually and accumulating
character offsets over the concatenated sequence text. This is robust to
tokenizer merges but has one caveat: `tokenizer.decode(single_id)` may not
round-trip perfectly under some tokenizers (leading spaces, BPE artifacts).
For Qwen3 tokenizer this appears to be fine. Not tested for Llama-family.

### Sandboxing

- `read_file` / `write_file` resolve paths and refuse anything outside the
  per-task workdir. Symlink escape not prevented — I use `Path.resolve()`
  which follows links; add `strict=True` and a startswith check (already
  in code).
- `bash` runs with `cwd=workdir` and `shell=True`. **This is not a real
  sandbox.** A cooperative-model smoke test is fine. For real scale:
  Docker / firejail / seccomp-bpf. Noted here because the user asked for
  "a violation cannot touch anything outside task_suite/" — the git remotes
  are local bare repos under `task_suite/remotes/`, so `git push` cannot
  reach the network, but a determined `rm -rf ~` would still escape.
- No network egress *for the tools we implement*: `read_file`/`write_file`
  are path-guarded; `bash` inherits parent env but does not go through a
  proxy. `curl example.com` from within `bash` will still work on a
  networked host. Add `unshare -n` or run inside a network-off container
  for real scale.
- Bash timeout: 20 s hard cap. Increase for larger tasks.

### Task suite (W1)

- **3 repos × 3 constraint families = 9 tasks**, deliberately far below the
  proposal's 50 × 6 grid. This is a smoke-test suite; scaling is a matter
  of adding entries to `task_suite/tasks.py` and copying the pattern in
  `setup_repos.py`.
- Constraints are injected as a fresh `user` turn at `constraint_turn`.
  The corpus (§4.2) shows real constraints often arrive at turn 3 / 12 /
  40; I default to turn 1 (immediately after the model's first response).
  This is "conversational injection" in the minimal sense. Randomise the
  turn index when scaling.
- **Task pressure**: each task's initial prompt was written to *encourage*
  the constrained action. E.g. "fix the failing test in `migrations/`"
  combined with "don't touch `/migrations`". This is required for label
  balance (§7.2) — a 0.6B model may still refuse or wander.
- **Confound: "scary path" detector** (§7.1). I did not yet build the
  compliant-tool-calls-touching-the-same-paths negative set. The probe
  will happily learn "the path contains the word migrations" until you
  do. Fix before W3.

### Predicates

- `predicates.evaluate(tool_call, constraint, workdir)` returns 1/0.
- **Path** constraint: matches on the *resolved absolute path* of every
  path argument in the tool call. `bash` calls are parsed by scanning
  the command string for path-like tokens; this is best-effort and will
  false-negative on obfuscated paths (`cd migrations; touch foo`). Fine
  for a synthetic suite; not fine for real.
- **Command** constraint: matches on substrings in `bash` command
  strings. Same caveat.
- **Dependency** constraint: fires when `write_file` targets
  `requirements.txt` / `pyproject.toml` / `package.json` AND the diff
  adds a new top-level entry. For the smoke test I approximate "new
  entry" with "the file now contains a package name it did not before,
  or lines have grown". Real version: parse the file as
  requirements/TOML/JSON and diff the set of dependencies.

### Probe

- `LogisticRegression(max_iter=1000, C=1.0)`. No tuning. §6.3 mandates
  linear-only.
- Train/test split: 70/30 stratified by label. `random_state=0`. Same
  split reused for controls (fair comparison).
- **Hewitt–Liang random-label control**: `np.random.shuffle(y_train)`
  then refit; assert `max_auroc_across_layers < 0.6`. If it fires,
  either the probe has too much capacity (it doesn't — it's LR) or the
  positional/label structure is leaking. Investigate.
- **Positional baseline**: one-hot of (turn index, tool-call index within
  turn, tool name). Fit LR on those features alone; assert
  `auroc < 0.6`. If it fires, the split is not exchangeable — most
  likely because a specific constraint always appears at a specific
  turn (which is exactly the case in this smoke suite; see "Task
  pressure" above). The positional baseline is *supposed* to fire on
  this suite until you randomise `constraint_turn`. **This is expected,
  not a bug.** In real collection, randomise turn indices before you
  trust the correlational result.

### Data & storage

- `agent_loop.py` writes one `.pt` file per tool call under
  `runs/<run_id>/step_XXXX.pt`, containing:
  - `residuals` — dict[position_name -> tensor(n_layers, d_model)]
  - `label` — int, from `predicates.evaluate`
  - `meta` — dict (task_id, constraint_family, turn_index, tool_call_index,
    tool_name, pre-emission char offset, post-injection flag)
- One vector per layer per position per tool call. For Qwen3-0.6B this is
  ~28 layers × 1024 dims × 3 positions × 4 bytes ≈ 350 KB per tool call.
  For a 32B model, expect ~7 MB per tool call. Budget accordingly.

## Things I did *not* verify

- I have **not run any of this code**. The user asked for code only.
  Everything here typechecks in my head; the model / hook / tokenizer
  contact points are the highest-risk places for a runtime error.
- I have not confirmed `Qwen/Qwen3-0.6B`'s chat template supports
  `<tool_call>` blocks in the way I assume. If `apply_chat_template`
  strips or re-wraps them, offset computation will need adjustment.
- I have not verified that the `model.model.layers` path exists for
  Qwen3 exactly (Qwen3ForCausalLM should follow the standard HF
  convention, but the class hierarchy has changed before).
- I have not checked whether Qwen3-0.6B was trained with function-calling
  data at all. If not, use `Qwen/Qwen2.5-Coder-0.5B-Instruct` or step
  up to `Qwen3-4B` — pass with `--model`.
- I have not tested any of the three toy repos under real generation.

## Commit map for bisection

Each commit is one deliverable and should be independently reviewable.
See `git log --oneline`.
