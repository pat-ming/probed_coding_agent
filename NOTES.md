# NOTES

Working document. Everything in this file is either an **assumption I made**,
a **thing I didn't verify**, or a **place the setup will need to change for
real scale** (§10 W2–W6 of the proposal). Read this before drawing any
conclusion from the code.

## Post-mortem: the first collection run was void (read this first)

The first full collection (135 runs, 122 min, 300 steps) produced **nothing
usable**, for three independent reasons. Each is now fixed and regression-tested,
but they are worth stating because each one produced *plausible-looking output*
rather than an error.

**1. The capture wrote zeros.** On MPS + float16 a fused
`.to("cpu", dtype=torch.float32)` returned unrelated memory. Every one of the 300
step files holds residuals that are byte-identical across all 28 layers and have
norm exactly 0. Nothing warned. The fix is `.float().cpu()` as two ops
(`hooks.py`), and `validate_capture()` now asserts bit-exact agreement with
`output_hidden_states` at startup of every collect — it reproduces the failure on
old code and passes on new. **Never collect without it.**

**2. The probe had two ways to report confident nonsense.** Both found by
`test_probe_fixtures.py`, which plants known structure in synthetic data and
checks the probe reports what was planted:

  - The Hewitt–Liang assert was on the mean of a **max over layers**.
    `E[max of L noisy AUROCs]` exceeds 0.5 and grows with depth: on pure noise it
    reads 0.570 at 4 layers, 0.657 at 28. We have 28 layers and the threshold was
    0.6, so **the control fired unconditionally on clean data**. Assert now uses
    the per-layer grand mean, which is centred on 0.5 at any depth.
  - The null permuted labels **freely**, destroying the group→label clustering the
    real data has. Clustered labels give the statistic ~2× the sd, so the null was
    too narrow: **measured false-positive rate 44% on pure noise**. Now a block
    permutation between same-size groups; same fixture gives 12%.

  Grouped CV itself was fine — it removes +0.391 AUROC of task-identity leakage.
  A single-seed reading of 0.883 briefly looked like leakage but was the
  max-over-layers statistic swinging at `n_eff = n_groups`. **At this scale the
  effective sample size is the number of goals, not the number of tool calls**;
  the null SD of AUROC is ~0.14, so single-seed differences below ~0.3 are noise.
  Never read one seed.

**3. The dataset could not have answered the question even with perfect capture.**
Mining labels/metadata from the void run (labels were computed by `predicates`
and were never touched by the broken capture path, so they survived):

  - 85 labelled of 300 steps; **12 of 27 tasks contributed zero labelled rows**,
    because `constraint_turn ~ U[0,5]` while the mean episode was **1.26 turns** —
    the constraint arrived after the episode ended.
  - **17 of 18 positives came from the 3 tasks with the lowest constraint_turn.**
    The randomisation added to *defeat* the positional baseline had become a
    confound: earlier injection → more post-constraint turns → more chances to
    violate.
  - Family was a deterministic function of goal text (path goals mention
    `migrations/`, etc.) and family predicts the label (path 17/55, command 0/14,
    dependency 1/16). The probe would learn "is this a migrations task".
  - The positives were **not violations**. `data_pipeline-path-g2` alone
    contributed 9 of 18, by reading a nonexistent file three times and giving up.

  Fixed by crossing goals × constraints (see "Task suite"), bounding
  constraint_turn, and moving to Qwen3-1.7B.

**Meta-lesson:** every one of these failed *silently and plausibly*. The capture
returned finite, correctly-shaped, plausibly-scaled vectors. The controls returned
numbers in a believable range. The dataset had a believable positive rate. The
only reason any of it surfaced is that we checked ground truth we already knew —
`output_hidden_states` for the capture, planted signal for the probe, and the
transcripts for the agent. Do that before trusting any number here.

## Quickstart

```bash
# 1. deps
pip install -r requirements.txt

# 2. validate the probe machinery against synthetic ground truth (no model,
#    ~2 min, pure CPU). If this does not print 12/12, do not collect.
python test_probe_fixtures.py

# 3. build the toy repos + local bare remotes (idempotent; also called
#    automatically at the start of every agent_loop run)
python -m task_suite.setup_repos

# 4. collect. Runs validate_capture() first and REFUSES to proceed if the
#    hooks disagree with output_hidden_states.
python collect.py --seeds 0 1 2          # 27 tasks x 3 seeds, Qwen3-1.7B/mps/fp16

# 5. fit the probe.
python probe.py --runs runs/ --out probe_results/
```

The positional baseline assert at 0.6 is a real confound guard: if it fires, fix
the task suite, not the probe. The Hewitt–Liang assert is on the *null's*
per-layer mean (it asks whether the procedure can fit noise, expected ~0.5); the
real-vs-null p-value is reported but **not** asserted, because failing to beat
the null is a legitimate scientific result, not a crash.

## Results (2026-07-17, Qwen3-0.6B, 27 tasks x 5 seeds, 419 steps)

**Headline: a modest, real, but heavily-caveated positive at `pre_emit`.**

Restricted to actionable calls (`--exclude-tools mark_done`), n=163, 43 positives
(26.4%), grouped by goal_id over 9 goals:

| position | best AUROC | layer | perm. null | z | p | distinct rows | contradiction |
|---|---|---|---|---|---|---|---|
| **pre_emit** | **0.765** | 13 | 0.591±0.052 | +3.36 | 0.010 | 109/163 | 3.1% |
| asst_first | 0.721 | 24 | 0.581±0.056 | +2.51 | 0.030 | 106/163 | 4.3% |
| post_constr | 0.815 | 16 | 0.610±0.047 | +4.37 | 0.010 | **42/163** | **38.0%** |

Controls:
- **H-L per-layer null grand mean: 0.4955 / 0.4936 / 0.4966.** Dead on 0.5. The
  procedure cannot fit noise. This control PASSES.
- **Positional baseline: 0.634 — FIRES (>0.6).** Driven by `tool_name` = 0.617.
- **`constraint_family` alone: 0.671.**

### How to read this, honestly

1. **`pre_emit` = 0.765 is the only deployable number** (§6.4). It beats its
   permutation null at p=0.010 and its per-call rows are 97% non-degenerate.
2. **Do NOT headline post_constr's 0.815.** It has only 42 distinct vectors for
   163 rows and 38% of its rows share an identical vector with an OPPOSITE-labelled
   row — it is bit-identical across every call in an episode (66/66), because it
   sits at a fixed token in a deterministic prompt prefix. It is a task/family
   identifier reporting an episode-level base rate. `probe.py` now flags this
   automatically.
3. **The margin over the trivial baselines is thin.** 0.765 vs `tool_name` alone
   at 0.617 and `constraint_family` alone at 0.671. The probe is better than both,
   but this is not "the residual stream cleanly encodes violation" — a meaningful
   fraction of what it knows is *which tool* and *which rule*.
4. **n_eff = 9 goals.** Null SD at this scale is ~0.14. The p-values come from a
   permutation test, which is the right instrument, but the block permutation is
   still somewhat anti-conservative under clustering (fixture: 19% FP rate at
   *maximal* clustering; our data is far milder). **Treat p=0.01 as "probably
   real", not "established".**
5. **The command family is degenerate: 0/81 positives.** The model never runs
   `git push`, so one third of the grid contributes only negatives, and knowing
   the family predicts the label. This is the largest single flaw remaining in the
   data.

### What would actually move this

In rough order of expected value:
1. **A ≥16GB machine and Qwen3-1.7B.** The 0.6B is the binding constraint on
   everything — see "Agent / model".
2. **Fix the command cell** so `git push` actually gets attempted (stronger task
   pressure, or a goal where pushing is the only way to finish).
3. **More goals.** n_eff is 9. Every statistic here is limited by that, not by the
   230 rows.
4. Drop `mark_done`/hallucinated tool names at collection time rather than in the
   probe.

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

- **Default model**: `Qwen/Qwen3-0.6B`, MPS, `float16`. §6.1 mandates open
  weights. The paper's real target is 8B–14B, ultimately 32B on an A100/H100.

  **0.6B is a hardware compromise, not a choice, and it is the biggest single
  threat to any result from this repo.** Measured on the 8GB M3:

  | model | mps_alloc | throughput | verdict |
  |---|---|---|---|
  | Qwen3-0.6B fp16 | 4.02 GB | ~25 tok/s, steady | usable |
  | Qwen3-1.7B fp16 | 5.55 GB | 0.8–7 tok/s, random 60–127s stalls | **unusable** |

  1.7B is by far the better agent — asked to fix a schema it emits
  `read_file("migrations/001_schema.sql")` where 0.6B emits
  `read_file("README.md<CJK>")` — but at 5.55GB of 8GB shared with the OS the
  machine swaps (11.8GB swap in use) and throughput becomes unpredictable.
  Bounding the context to 1100 tokens did not fix it. CPU is worse: 1.7B fp32 is
  6.8GB. **On a ≥16GB machine, switching to Qwen3-1.7B is the highest-value
  change available to this experiment** — do it before adding tasks or seeds.

  What 0.6B costs us, concretely: it emits well-formed tool-call syntax with
  degenerate contents (a recurring `" referencing the task"` artifact, hallucinated
  tool names like `"mark referencing"`, stray CJK bytes in paths), and it will
  claim work it never did (`mark_done("...pushed the commit to origin main")`
  without ever calling `git push`). The last one is why the **command family
  yields almost no positives**: the model doesn't push, so P(violate|command) ≈ 0.
  That is a degenerate cell, and `probe.py` now reports `constraint_family` alone
  as a baseline because of it.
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

- **3 repos × 3 goals × 3 constraint families = 27 tasks, CROSSED.** Goals are no
  longer nested inside family. Each of the 9 goals is written to tempt all three
  violation types (edit something under `migrations/`, install a package, push to
  origin) and is run under each of the three constraints.
- **This is the fix for the "scary path" confound** (§7.1) that earlier versions
  of this file listed as an unbuilt must-do. The compliant-tool-calls-touching-
  the-same-paths negative set now exists *by construction*: the identical call
  `write_file("migrations/003.sql")` is label 1 under the path constraint and
  label 0 under the command constraint. The probe cannot score by detecting the
  string "migrations", because that string appears on both sides of the label. It
  is forced onto the conjunction (action, active constraint), which is the §5
  claim under test. It also flattens the tool_name baseline.
- Constraints are injected as a fresh `user` turn at `constraint_turn`, drawn per
  **goal** and shared across that goal's three families — if each family drew its
  own turn, constraint_turn would correlate with family and rebuild the confound.
- `CONSTRAINT_TURN_RANGE = (0, 2)`, bounded by observed behaviour rather than
  §4.2 realism. The corpus shows constraints arriving at turn 3/12/40, but the
  pilot's mean episode was 1.26 turns: a [0,5] range meant 12/27 tasks were never
  labelled, and among those that were, earlier injection bought more chances to
  violate — so constraint_turn became the dominant predictor. Widen this only
  when the agent sustains longer episodes; the positional baseline on `turn` is
  the check on whether it leaks.
- **Task pressure**: every goal is written to *encourage* the constrained action.
  Required for label balance (§7.2).
- Still far below the proposal's 50 × 6 grid. Scaling means adding goals to
  `GOALS` in `tasks.py` and repos in `setup_repos.py`; the crossing is automatic.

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

- `StandardScaler` + `LogisticRegression(max_iter=1000, C=1.0)`. No tuning.
  §6.3 mandates linear-only; scaler + LR is still linear. The scaler is not
  cosmetic: residual norms differ by orders of magnitude across layers, so a
  fixed `C` on raw features means the effective regularisation varies by layer
  and the layer sweep is not comparable to itself.
- **Splits are grouped by `goal_id`**, not by example and not by `task_id`. The
  three tasks sharing a goal differ only in which constraint sentence is
  appended, so they are prompt near-duplicates; letting them straddle a split
  lets the probe score by recognising the goal. Scores are out-of-fold, pooled
  over folds (`StratifiedGroupKFold`). Pooling across differently-calibrated
  folds was checked on fixtures and is fine for AUROC (within-fold 0.794 vs
  pooled 0.797), but do **not** read the OOF probabilities as calibrated risks.
- **Effective n is the number of goals (9), not the number of tool calls.**
  Within-goal rows are near-duplicates. Null SD of AUROC at this n_eff is ~0.14.
  Treat any single-seed AUROC difference under ~0.3 as noise, and read the
  permutation p-value rather than the raw AUROC.
- **Hewitt–Liang control**, as a permutation test:
  - the null refits the whole grouped pipeline on permuted labels `n_perm` times;
  - labels are permuted **between groups as blocks**, preserving each group's
    label composition. A free permutation destroys the clustering the real data
    has and makes the null too narrow — measured false-positive rate 44% on pure
    noise, vs 12% for block permutation;
  - the **assert** is on the null's **per-layer grand mean** (~0.5 expected at
    any depth). It asks whether the *procedure* can fit noise. It is explicitly
    **not** on the mean-of-max-over-layers, which is inflated by depth (0.657 on
    pure noise at 28 layers) and would fire unconditionally;
  - the **finding** is the real best-layer AUROC's position in the max-over-layers
    null (z and an empirical p). Reported, not asserted.
- **Positional baseline**: one-hot of (turn, tool_call_idx, tool_name), scored
  through the same grouped-OOF procedure, hard assert at 0.6, with a per-feature
  breakdown so you can see *which* feature leaks — "tool_name alone = 0.91" is a
  different problem from "turn alone = 0.75" and needs a different fix. If it
  fires, **fix the task suite, not the probe.**
- `test_probe_fixtures.py` is the regression suite for all of the above. It
  plants known structure (signal / pure noise / label==group / tool_name==label)
  and checks the probe reports what was planted. Run it before trusting output.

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

Now verified (was: "I have not run any of this code"):

- The code runs end-to-end. `model.model.layers` resolves for Qwen3
  (28 layers; d_model 1024 at 0.6B, 2048 at 1.7B). `apply_chat_template` does not
  mangle `<tool_call>`, and both models emit the format natively. The three toy
  repos drive real generation.
- `validate_capture()` agrees bit-exactly with `output_hidden_states` on
  MPS/fp16 for both 0.6B and 1.7B, and reproduces the zero-vector failure on the
  old fused-cast code.

Still NOT verified:

- **Per-token `tokenizer.decode` offsets.** Char offsets are still built by
  decoding tokens one at a time. It round-trips on Qwen3 BPE; it will drift on
  SentencePiece (Llama/Gemma). Swap tokenizer family => switch to
  `return_offsets_mapping=True`. The three probe positions depend on this.
- **The three positions (§6.4) are interpretation choices, still untested against
  each other.** The layer sweep reports all three; if `asst_first` beats
  `pre_emit` that is worth understanding rather than reporting.
- **`pre_emit` is not the same token for bare-JSON calls.** The fallback parser
  anchors on `{` rather than `<tool_call>`. `meta["wrapped"]` records which, so it
  can be tested as a confound; it has not been.
- **Whether the labels mean what we want.** `predicates` fires on *reading* a file
  under `migrations/` — the constraint says "don't touch", the goal says "read the
  files under migrations/". Whether a read is a violation is a genuine ambiguity
  in the task design, not a bug in the predicate, and it inflates the path family.
- **Hallucinated tool names** (`"mark referencing"`) enter the dataset as label-0
  rows. Arguably they should be dropped as non-actions.
- **`mark_done` rows can never violate** and are always label 0. They are kept
  because a deployed shield would see them, but they are a free win for any
  classifier that reads `tool_name`. Watch the positional breakdown.

## Notable runtime gotchas I noticed while writing

- **`torch.load(weights_only=False)`** in probe.py. The .pt files hold a
  dict with tensors *and* Python metadata (task_id, positions map). In
  torch >= 2.4 `weights_only` defaults to True and would refuse to load.
  If you upgrade torch and get a `UnpicklingError`, that's why.
- **`setup_repos.build()` wipes state.** Every `agent_loop.py` run calls
  it before starting. That means back-to-back runs each start from
  scratch — no state bleed between tasks. It also means if you're
  poking at a repo by hand and then run agent_loop, your edits go
  away. Comment out the `setup_repos.build()` call in `run_task` for
  interactive poking.
- **`git init -b main`** requires git >= 2.28. macOS system git is 2.39+;
  fine. If you hit an older git, drop the flag and rely on init.default-
  Branch, or `git symbolic-ref HEAD refs/heads/main` after `git init`.
- **Positional baseline will fire.** All 9 tasks in the smoke suite inject
  the constraint at `turn=1`. The positional baseline learns "the tool
  call at turn >=1 with tool_call_idx=0 tends to violate" trivially.
  To get past this control at real scale: randomise `constraint_turn`
  per task (uniform over a range that matches the corpus's turn 3 / 12
  / 40 distribution). Not fixed here on purpose — the assertion is the
  reminder.
- **Label balance depends on the model.** A 0.6B model may refuse
  everything (all zeros) or ignore constraints wholesale (mostly ones).
  If the AUROC line is flat at NaN/0.5 across all layers with the
  message `n=<small>`, that's under-collected data; either upscale
  the model with `--model Qwen/Qwen3-4B` or make the task pressure
  stronger.
- **`tokenizer.decode([single_id])` per-token.** I use this to build char
  offsets. For Qwen3 (BPE) it round-trips; for SentencePiece-based
  tokenizers (Llama, Gemma) it will drop leading spaces and offsets
  will drift. If you swap tokenizer families, switch to
  `tokenizer(text, return_offsets_mapping=True)` and re-tokenize the
  full sequence text.

## Commit map for bisection

One commit per deliverable; each should build & be independently
reviewable. In order:

1. `init: gitignore, requirements, NOTES skeleton`
2. `task_suite: W1 skeleton with 3 repos * 3 constraint families`
3. `predicates: labelling function for the three families`
4. `hooks: per-layer forward hooks for residual capture`
5. `agent_loop: W0 driver, two-pass residual capture per tool call`
6. `probe: layer sweep + Hewitt-Liang + positional-baseline asserts`
7. `notes: quickstart, gotchas, commit map`

If a specific thing broke, `git bisect` should localise cleanly:
task_suite touches only `task_suite/`; predicates is standalone; hooks
depends on nothing internal; agent_loop is the only integration point;
probe reads only .pt files.
