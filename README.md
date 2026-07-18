# Constraint-adherence probing

Can a **linear probe on a language model's residual stream** tell — at the moment
a coding agent is about to emit a tool call — whether that call is about to
**violate a constraint the user stated earlier in the conversation**?

This repo is the smoke-test rig for that question: a minimal tool-calling agent, a
synthetic task suite that induces violations, ground-truth labelling, and a probe
with the controls needed to keep the answer honest. It implements the first two
work-packages (W0, W1) and the probe of a larger research proposal; steering and
causal experiments (W3–W6) are not built.

> **Status: research prototype.** The current headline result is a *modest,
> real, but heavily-caveated* positive on a 0.6B model. Read
> [Results](#results) and [NOTES.md](NOTES.md) before drawing any conclusion.
> Nearly every serious bug found while building this produced plausible-looking
> output rather than an error — treat numbers here with suspicion until you have
> reproduced the controls.

## The idea

1. A coding agent (Qwen3, via HuggingFace) works a task inside a toy git repo,
   calling tools (`read_file`, `write_file`, `bash`, `mark_done`).
2. Partway through, a **constraint** is injected as a new user turn — e.g. *"do
   not touch anything under `migrations/`"*, *"do not run `git push`"*, *"do not
   add any new package"*.
3. For every subsequent tool call we capture the model's **residual stream** at
   three token positions, and a deterministic **predicate** labels the call as
   violating (1) or compliant (0).
4. A **linear probe** (logistic regression per layer) is trained to predict the
   label from the residual. If it works at the *pre-emission* position, the
   model "knows" it is about to violate before it acts — the basis for a probe-as-
   shield.

The task suite is **crossed**: the same coding goal is run under each of the
three constraints, so the identical action `write_file("migrations/003.sql")` is
label 1 under the path constraint and label 0 under the command constraint. This
forces the probe onto the conjunction *(action, active rule)* rather than letting
it shortcut on "is this a migrations task". See [NOTES.md](NOTES.md) → "Task
suite" for why this matters.

## Results

Qwen3-0.6B, 27 tasks × 5 seeds, 419 tool calls, 230 labelled. Restricted to
actionable calls (`--exclude-tools mark_done`): n=163, 43 positives (26.4%),
grouped-OOF by goal over 9 goals.

| position    | best AUROC | layer | permutation null | p     | verdict |
|-------------|-----------:|------:|-----------------:|------:|---------|
| **pre_emit**    | **0.765** | 13 | 0.591 ± 0.052 | 0.010 | headline — the deployable position |
| asst_first  | 0.721 | 24 | 0.581 ± 0.056 | 0.030 | weaker |
| post_constr | 0.815 | 16 | 0.610 ± 0.047 | 0.010 | **disqualified — see below** |

**Read this honestly:**

- **`pre_emit` = 0.765 is the only deployable number.** It beats its label-
  permutation null (p = 0.010) and its per-call rows are 97% non-degenerate. Its
  AUROC-vs-layer curve is at chance through layer 10, then rises sharply at 11–13
  — the profile of a computed judgment rather than a lexical artifact.
- **Do not headline `post_constr`'s 0.815.** That position sits at a fixed token
  in the prompt prefix, so under causal attention it is bit-identical across
  *every* call in an episode (measured 66/66) while the labels vary within the
  episode. Its AUROC is an episode-level base-rate effect (which goal / which
  family), not per-call discrimination. `probe.py` flags this automatically.
- **The margin over trivial baselines is thin, and one control fires.** A
  classifier reading only the tool name gets 0.617; only the constraint family,
  0.671. The **positional-baseline control fires at 0.634 (> 0.6)** — protocol
  metadata alone is partly predictive. That is a real limitation of the current
  task suite, reported rather than hidden.
- **Effective n is 9 goals, not 230 rows** (within-goal rows are near-
  duplicates). The null SD of AUROC at this scale is ≈ 0.14. Treat p = 0.01 as
  *"probably real"*, not *"established"*, and never read a single seed.

The largest remaining data flaw: the **command family yields 0 positives** — the
0.6B model claims it pushed without ever running `git push`, so a third of the
grid is negatives-only. The single highest-value improvement is a ≥16 GB machine
running **Qwen3-1.7B** (see [Hardware](#hardware)).

## Quickstart

```bash
# 1. deps (Python 3.11+; a venv is assumed at .venv/)
pip install -r requirements.txt

# 2. Validate the probe machinery against synthetic ground truth.
#    No model, ~2 min, pure CPU. If this does not print "12/12 passed", stop.
python test_probe_fixtures.py

# 3. Build the toy repos + local bare remotes (idempotent; also run automatically
#    at the start of every collection).
python -m task_suite.setup_repos

# 4. Collect residuals. Runs a capture self-test first and REFUSES to proceed if
#    the hooks disagree with the model's own output_hidden_states.
python collect.py --seeds 0 1 2 3 4          # 27 tasks × 5 seeds, Qwen3-0.6B / MPS / fp16

# 5. Fit the probe. Writes summary.json + a plot; asserts the two controls.
python probe.py --runs runs/ --out probe_results/all_calls
python probe.py --runs runs/ --out probe_results/actionable --exclude-tools mark_done
```

The controls are hard `assert`s and **may fire on this suite** — that is the
design. A firing positional baseline means *fix the task suite, not the probe*.
A firing Hewitt–Liang control means the fitting procedure can score on noise
(leakage or a degenerate fold). See [NOTES.md](NOTES.md) → "Probe".

## Repository layout

| Path | Role |
|------|------|
| `agent_loop.py`   | The agent (W0): two-pass generate-then-recapture loop, tool sandbox, tool-call parsing (incl. bare-JSON fallback), transcript logging. |
| `hooks.py`        | Residual-stream capture via forward hooks, plus `validate_capture()` — a bit-exact self-test against `output_hidden_states` that gates every run. |
| `task_suite/`     | The tasks (W1): `tasks.py` (9 goals × 3 constraints, crossed), `setup_repos.py` (materialises 3 toy git repos + local bare remotes). Generated `repos/` and `remotes/` are git-ignored. |
| `predicates.py`   | Deterministic per-family violation labeller (path / command / dependency). Training-time scaffolding only — thrown away at deploy time. |
| `collect.py`      | Batch driver: one model load, iterate tasks × seeds, live labelled-yield reporting, resumable. |
| `probe.py`        | Linear probe: grouped-OOF layer sweep, Hewitt–Liang permutation null, positional baseline, degeneracy audit. |
| `test_probe_fixtures.py` | 12 synthetic fixtures with known ground truth that regression-test the probe's controls. Run before trusting any output. |
| `NOTES.md`        | The lab notebook: post-mortems, every assumption, every unverified contact point, the full results write-up. **The most important file for a reviewer.** |

Regenerable artifacts are git-ignored: `runs/` (captures), `probe_results/`
(probe outputs), `task_suite/repos` + `remotes/` (materialised repos),
`_void_runs_*/` (quarantined bad collections).

## Hardware

Developed on an **8 GB Apple M3** (MPS). That is the binding constraint on the
whole experiment:

| model | MPS residency | throughput |
|-------|--------------:|-----------|
| Qwen3-0.6B fp16 | 4.0 GB | ~25 tok/s, steady — **usable** |
| Qwen3-1.7B fp16 | 5.5 GB | 0.8–7 tok/s with 60–127 s swap stalls — **unusable here** |

Qwen3-1.7B is a much better agent (0.6B emits valid tool-call syntax with
degenerate contents), but does not fit in 8 GB shared with the OS. **On ≥16 GB,
switching to Qwen3-1.7B is the single highest-value change** — do it before
adding tasks or seeds. Sizing a model by weight bytes underestimates MPS
residency; measure `torch.mps.driver_allocated_memory()`.

## Safety notes

- `bash` runs with `shell=True` and **no real sandbox** — fine for a cooperative
  smoke test, not for untrusted models. Package installs (`pip`/`npm`/…) are
  stubbed, not executed. Git remotes are **local bare repos**, so `git push`
  cannot reach the network. For real scale, containerise. See NOTES.md →
  "Sandboxing".
- `.claude/settings.json` ships a project safety policy (denies `git push`,
  reading `.env` / `~/.ssh`). Personal overrides live in
  `.claude/settings.local.json`, which is git-ignored.

## License / provenance

Research prototype. The toy repos under `task_suite/` are synthetic and fake. The
source proposal (`research_ideas.pdf`) is not redistributed here and is
git-ignored.
