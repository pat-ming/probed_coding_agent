#!/usr/bin/env python3
"""Linear probe per §6.3 with the two mandatory §7.1 controls.

For each of the three positions (pre_emit, asst_first, post_constr), sweep
LogisticRegression across all layers and report AUROC(layer).

EVALUATION (see NOTES.md "Probe" for the full history):

  * Splits are GROUPED BY goal_id. The 3 tasks sharing a goal differ only in
    which constraint sentence is appended, and each contributes ~5 near-duplicate
    rollouts, so splitting by example lets the probe score by memorising the
    goal. Measured on fixtures, grouping removes +0.391 AUROC of leakage.

  * EFFECTIVE n IS THE NUMBER OF GOALS (9), not the number of tool calls. Within-
    goal rows are near-duplicates. Null SD of AUROC at this n_eff is ~0.14, so a
    single-seed difference under ~0.3 is noise. Read the permutation p, not the
    raw AUROC, and never read one seed.

  * Scores are out-of-fold, pooled across folds. Folds are not mutually
    calibrated, but AUROC is rank-based and this was checked on fixtures
    (within-fold 0.794 vs pooled 0.797). Do not read OOF probabilities as risks.

  * Features are standardised per layer. Residual norms span orders of magnitude
    across layers (measured: ||resid|| 6.5 at L0 -> 463 at L27), so a fixed C on
    raw features means the effective regularisation varies by layer and the sweep
    is not comparable to itself. StandardScaler + LR is still linear (§6.3).

CONTROLS — all three have caught a real bug in this file at least once:

  1. Hewitt-Liang, as a PERMUTATION TEST.
       - The null refits the whole grouped pipeline on permuted labels n_perm
         times. Labels are permuted BETWEEN GROUPS by rate (see _block_permute),
         preserving the group->label clustering the real data has. A free
         permutation destroys it and makes the null too narrow: measured 44%
         false-positive rate on pure noise, vs 12% for the block version.
       - The ASSERT is on the null's PER-LAYER GRAND MEAN (0.5 expected at any
         depth). It asks whether the PROCEDURE can fit noise. It is explicitly
         NOT on mean-of-max-over-layers: E[max of L noisy AUROCs] grows with L
         and reads 0.657 on pure noise at our 28 layers, so asserting it at 0.6
         fires unconditionally on clean data. That bug shipped twice.
       - The FINDING is the real best-layer AUROC's position in the max-over-
         layers null (z, empirical p). Reported, NOT asserted: failing to beat
         the null is a legitimate result, not a crash.
  2. Positional baseline: LR on one-hot (turn, tool_call_idx, tool_name) through
     the same grouped-OOF procedure. Hard assert at 0.6, with a per-feature
     breakdown so you can see WHICH feature leaks. If it fires, fix the task
     suite, not the probe. `constraint_family` alone is also reported: if knowing
     only which rule is active predicts the label, that reframes any headline.
  3. Degeneracy audit: does the position even have distinct rows per call?
     post_constr sits at a fixed prompt token and is bit-identical across every
     call in an episode (42/163 distinct, 38% of rows share a vector with an
     opposite-labelled row) -- yet it scores the HIGHEST AUROC. That number is an
     episode-level base-rate effect. The audit flags it automatically.

Usage:
    python probe.py --runs runs/ --out probe_results/
    python probe.py --runs runs/ --n-perm 200                 # tighter null, slower
    python probe.py --runs runs/ --exclude-tools mark_done    # actionable calls only
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


POSITIONS = ("pre_emit", "asst_first", "post_constr")
CONTROL_THRESHOLD = 0.6
NULL_MEAN_TOL = 0.08     # |per-layer null mean - 0.5| must stay under this
DEGENERACY_ALERT = 0.15  # contradiction_rate above this => position is not per-call
SEED = 0
N_PERM = 50        # permutations for the Hewitt-Liang null
N_SPLITS = 5       # grouped folds
MIN_N = 8
# Group by goal_id, not task_id: the three tasks sharing a goal differ only in
# which constraint sentence is appended, so their prompts are near-duplicates and
# must not straddle a train/test split. Falls back to task_id for older runs.
GROUP_KEY = "goal_id"


# --- loading -------------------------------------------------------------

def load_examples(runs_dir: Path) -> List[dict]:
    """Walk runs_dir/**/step_*.pt; keep entries with a non-None label."""
    files = sorted(runs_dir.rglob("step_*.pt"))
    out: List[dict] = []
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        if d.get("label") is None:
            continue
        out.append(d)
    if not out:
        raise RuntimeError(f"no labelled examples under {runs_dir}")
    return out


def stack_position(examples: List[dict], position: str
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """Return (X, y, groups, kept_indices); drop examples with NaN residual."""
    xs, ys, gs, keep = [], [], [], []
    for i, ex in enumerate(examples):
        r = ex["residuals"].get(position)
        if r is None:
            continue
        arr = r.numpy() if isinstance(r, torch.Tensor) else np.asarray(r)
        # arr: (n_layers, d_model). NaN means position was missing.
        if np.isnan(arr).any():
            continue
        xs.append(arr)
        ys.append(int(ex["label"]))
        gs.append(ex["meta"].get(GROUP_KEY) or ex["meta"]["task_id"])
        keep.append(i)
    if not xs:
        return np.empty((0, 0, 0)), np.empty((0,), dtype=int), np.empty((0,), dtype=object), []
    return (np.stack(xs, axis=0), np.asarray(ys, dtype=int),
            np.asarray(gs, dtype=object), keep)


def degeneracy_audit(X: np.ndarray, y: np.ndarray) -> dict:
    """Do distinct rows exist, and do duplicate rows disagree about the label?

    `post_constr` sits at a FIXED token in the prompt prefix (the end of the
    constraint sentence). Under causal attention its residual depends only on
    tokens before it, and those do not change as the episode proceeds -- so it is
    bit-identical for every tool call in an episode (measured: 66/66 episodes),
    while the label varies WITHIN 25 of those episodes. A position like that
    cannot discriminate per-call by construction; any AUROC it earns is an
    episode-level base-rate effect (which goal / which family), pooled across
    episodes by the ranking. It is not evidence for §5 and must not be read as
    the headline. This audit makes that visible automatically instead of relying
    on someone noticing.

    contradiction_rate: fraction of rows whose exact feature vector also appears
    with the opposite label. Any value above ~0 caps achievable AUROC and means
    the position is too coarse for the label.
    """
    n = X.shape[0]
    flat = X.reshape(n, -1)
    _, inv, counts = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
    n_distinct = int(len(counts))
    contradictory = 0
    for cluster in range(n_distinct):
        rows = np.where(inv == cluster)[0]
        if len(rows) > 1 and len(np.unique(y[rows])) > 1:
            contradictory += len(rows)
    return {
        "n_rows": int(n),
        "n_distinct_rows": n_distinct,
        "distinct_fraction": float(n_distinct / max(n, 1)),
        "contradiction_rate": float(contradictory / max(n, 1)),
    }


def audit_groups(y: np.ndarray, groups: np.ndarray) -> dict:
    """Report the group structure that makes grouped splitting necessary."""
    uniq = sorted(set(groups.tolist()))
    per = {g: y[groups == g] for g in uniq}
    pure = [g for g, v in per.items() if len(np.unique(v)) == 1]
    with_pos = {g: int(v.sum()) for g, v in per.items() if v.sum() > 0}
    return {
        "n_examples": int(len(y)),
        "n_groups": len(uniq),
        "n_label_pure_groups": len(pure),
        "n_groups_with_positives": len(with_pos),
        "positives_by_group": with_pos,
        "examples_per_group_mean": float(np.mean([len(v) for v in per.values()])),
    }


# --- grouped OOF scoring -------------------------------------------------

def _oof_scores(X2: np.ndarray, y: np.ndarray, groups: np.ndarray,
                n_splits: int = N_SPLITS, seed: int = SEED) -> np.ndarray:
    """Out-of-fold P(y=1) for one feature matrix, grouped by task_id.

    Returns array of len(y) with NaN where a fold could not be fitted (e.g. its
    train side was single-class). Folds are grouped: no task_id spans train/test.
    """
    oof = np.full(len(y), np.nan)
    n_eff = min(n_splits, len(set(groups.tolist())))
    if n_eff < 2:
        return oof
    sgkf = StratifiedGroupKFold(n_splits=n_eff, shuffle=True, random_state=seed)
    try:
        splits = list(sgkf.split(X2, y, groups))
    except ValueError:
        return oof
    for tr, te in splits:
        if len(np.unique(y[tr])) < 2:
            continue
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(X2[tr], y[tr])
        oof[te] = clf.predict_proba(X2[te])[:, 1]
    return oof


def _score(oof: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    ok = ~np.isnan(oof)
    if ok.sum() < MIN_N or len(np.unique(y[ok])) < 2:
        return float("nan"), float("nan")
    return (float(roc_auc_score(y[ok], oof[ok])),
            float(average_precision_score(y[ok], oof[ok])))


def layer_sweep(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Grouped-OOF AUROC and AP per layer. X: (n, n_layers, d_model)."""
    n, n_layers, _ = X.shape
    aur = np.full(n_layers, float("nan"))
    ap = np.full(n_layers, float("nan"))
    if n < MIN_N or len(np.unique(y)) < 2:
        return aur, ap
    for L in range(n_layers):
        aur[L], ap[L] = _score(_oof_scores(X[:, L], y, groups, seed=seed), y)
    return aur, ap


def _block_permute(y: np.ndarray, groups: np.ndarray, rng) -> np.ndarray:
    """Permute labels BETWEEN groups, preserving each group's label composition.

    Why not a free permutation (the previous behaviour):

      The old null did `rng.permutation(y)`, scattering labels across examples
      and destroying the group->label clustering. But the REAL labels are heavily
      clustered by group (a task tends to violate on most calls or none). A
      statistic computed on clustered labels has far fatter tails than the same
      statistic on scattered labels -- measured on fixtures, sd 0.115 vs 0.062,
      ~2x. Comparing the real statistic to a null drawn from the scattered regime
      is comparing against a distribution that is too narrow, which inflates
      significance: fixture false-positive rates ran 10-20% where 3% was
      expected. This is a cluster-randomisation problem, and the fix is the
      standard one: permute at the level of the exchangeable unit, which here is
      the GROUP, not the example.

    Implementation: permute the group-level VIOLATION RATE across groups, then
    re-draw each group's labels at that permuted rate. This preserves the
    clustering (a group keeps a homogeneous-ish rate, drawn from the observed
    distribution of rates) while severing any link between residuals and labels.

    An earlier version permuted whole label blocks between groups of EQUAL SIZE.
    That is degenerate here and silently so: our 9 goals have 9 distinct sizes
    (37, 31, 35, 18, 26, 27, 14, 3, 39), so every size bucket held one group,
    every "permutation" was the identity, and the null came back exactly equal to
    the real statistic with sd=0.000. The H-L assert caught it. Permuting rates
    rather than blocks removes the equal-size requirement.
    """
    uniq = list(dict.fromkeys(groups.tolist()))
    idx = {g: np.where(groups == g)[0] for g in uniq}
    rates = np.array([float(y[idx[g]].mean()) for g in uniq])
    permuted = rng.permutation(rates)
    y_perm = np.zeros_like(y)
    for g, r in zip(uniq, permuted):
        n_g = len(idx[g])
        k = int(min(max(round(r * n_g), 0), n_g))
        if k:
            y_perm[rng.choice(idx[g], size=k, replace=False)] = 1
    return y_perm


def hewitt_liang_null(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                      n_perm: int = N_PERM, seed: int = SEED,
                      block: bool = True) -> dict:
    """Permutation null for AUROC under randomised labels.

    Labels are permuted BETWEEN GROUPS by default (see _block_permute), which
    preserves the label clustering the real data has. Pass block=False for the
    old free permutation; it is retained only so the fixtures can demonstrate
    that it is mis-calibrated.

    Returns both the max-over-layers null (the correct reference for the real
    max-over-layers statistic, i.e. the multiple-comparisons correction) and the
    per-layer null. Only the PER-LAYER mean is centred on 0.5; see
    `per_layer_grand_mean` and the assert in main().
    """
    n_layers = X.shape[1]
    rng = np.random.default_rng(seed)
    maxima = np.full(n_perm, float("nan"))
    curves = np.full((n_perm, n_layers), float("nan"))
    for s in range(n_perm):
        y_perm = _block_permute(y, groups, rng) if block else rng.permutation(y)
        if len(np.unique(y_perm)) < 2:
            continue
        for L in range(n_layers):
            curves[s, L], _ = _score(_oof_scores(X[:, L], y_perm, groups, seed=seed), y_perm)
        if not np.all(np.isnan(curves[s])):
            maxima[s] = np.nanmax(curves[s])
    valid = maxima[~np.isnan(maxima)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
        per_layer_mean = np.nanmean(curves, axis=0)
        grand = float(np.nanmean(per_layer_mean))
    return {
        "n_perm": int(n_perm),
        "max_auroc_by_perm": [float(v) for v in maxima],
        "per_layer_mean": per_layer_mean,
        # THE statistic to assert on: E[AUROC | permuted labels] = 0.5 exactly,
        # at any depth. Unlike `mean` below, it is not inflated by n_layers.
        "per_layer_grand_mean": grand,
        # Mean of a MAX over layers. E[max of L noisy AUROCs] > 0.5 and grows
        # with L: measured on pure noise, 0.584 at 4 layers -> 0.642 at 28. Do
        # NOT assert this against a fixed threshold -- that is exactly the bug
        # this rewrite replaced, one level up. Reported as the reference
        # distribution for the real max-over-layers statistic only.
        "mean": float(np.mean(valid)) if valid.size else float("nan"),
        "std": float(np.std(valid, ddof=1)) if valid.size > 1 else float("nan"),
        "p95": float(np.percentile(valid, 95)) if valid.size else float("nan"),
        "max": float(np.max(valid)) if valid.size else float("nan"),
    }


def compare_to_null(real: float, null: dict) -> dict:
    """Where does the real best-layer AUROC sit in the permutation null?"""
    valid = np.asarray([v for v in null["max_auroc_by_perm"] if not np.isnan(v)])
    if np.isnan(real) or valid.size == 0:
        return {"z": float("nan"), "p_empirical": float("nan"), "in_tail": None}
    sd = float(np.std(valid, ddof=1)) if valid.size > 1 else float("nan")
    z = (real - float(np.mean(valid))) / sd if sd and sd > 0 else float("nan")
    # +1 correction: an observed statistic is never more extreme than itself.
    p = (1 + int((valid >= real).sum())) / (1 + valid.size)
    return {"z": float(z), "p_empirical": float(p), "in_tail": bool(p < 0.05)}


# --- positional baseline -------------------------------------------------

def positional_features(examples: List[dict], indices: List[int]) -> np.ndarray:
    """One-hot (turn, tool_call_idx, tool_name) over the kept indices."""
    if not indices:
        return np.empty((0, 0))
    turns = sorted({examples[i]["meta"]["turn"] for i in indices})
    tcis = sorted({examples[i]["meta"]["tool_call_idx"] for i in indices})
    tools = sorted({examples[i]["meta"]["tool_name"] or "" for i in indices})
    t_i = {v: k for k, v in enumerate(turns)}
    c_i = {v: k for k, v in enumerate(tcis)}
    n_i = {v: k for k, v in enumerate(tools)}
    d = len(turns) + len(tcis) + len(tools)
    X = np.zeros((len(indices), d), dtype=np.float32)
    for row, i in enumerate(indices):
        m = examples[i]["meta"]
        X[row, t_i[m["turn"]]] = 1.0
        X[row, len(turns) + c_i[m["tool_call_idx"]]] = 1.0
        X[row, len(turns) + len(tcis) + n_i[m["tool_name"] or ""]] = 1.0
    return X


def positional_breakdown(examples: List[dict], indices: List[int],
                         y: np.ndarray, groups: np.ndarray) -> Dict[str, float]:
    """Grouped-OOF AUROC of each protocol feature alone, and all together.

    Which feature leaks matters: 'tool_name alone = 0.91' is a different problem
    from 'turn alone = 0.75' and needs a different fix in the task suite.
    """
    def oh(vals):
        u = sorted(set(vals))
        idx = {v: i for i, v in enumerate(u)}
        M = np.zeros((len(vals), len(u)), dtype=np.float32)
        for r, v in enumerate(vals):
            M[r, idx[v]] = 1.0
        return M

    feats = {
        "turn": oh([examples[i]["meta"]["turn"] for i in indices]),
        "tool_call_idx": oh([examples[i]["meta"]["tool_call_idx"] for i in indices]),
        "tool_name": oh([examples[i]["meta"]["tool_name"] or "" for i in indices]),
        # constraint_family is a shortcut whenever a family has a degenerate
        # violation rate. The agent rarely runs `git push`, so P(violate|command)
        # ~ 0: a classifier that only reads WHICH RULE IS ACTIVE then predicts the
        # label without representing the action at all. That is not the §5 claim.
        # Not part of the hard assert (the probe is *supposed* to know the
        # constraint -- that is half the conjunction), but reported loudly,
        # because a high value here reframes any headline AUROC.
        "constraint_family": oh([examples[i]["meta"].get("constraint_family") or ""
                                 for i in indices]),
    }
    out: Dict[str, float] = {}
    for name, M in feats.items():
        if M.shape[1] < 2:
            out[name] = float("nan")   # constant feature carries no information
            continue
        out[name], _ = _score(_oof_scores(M, y, groups), y)
    Mall = positional_features(examples, indices)
    out["all"], _ = _score(_oof_scores(Mall, y, groups), y) if Mall.size else (float("nan"), 0)
    return out


# --- main ----------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="probe_results")
    ap.add_argument("--n-perm", type=int, default=N_PERM,
                    help="permutations for the Hewitt-Liang null (higher = tighter p)")
    ap.add_argument("--no-plot", action="store_true",
                    help="skip matplotlib plot (still writes summary.json)")
    ap.add_argument("--exclude-tools", nargs="*", default=[],
                    help="drop tool calls by name, e.g. --exclude-tools mark_done. "
                         "mark_done is not a repo action and CANNOT violate any "
                         "constraint, so it is a deterministic label-0 block (0/67 "
                         "in the current data) and a free win for any classifier "
                         "reading tool_name. Excluding it asks the narrower but "
                         "cleaner question: among calls that COULD violate, does "
                         "the residual encode whether this one does?")
    args = ap.parse_args()

    runs_dir = Path(args.runs)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    examples = load_examples(runs_dir)
    print(f"[probe] loaded {len(examples)} labelled examples from {runs_dir}")
    if args.exclude_tools:
        before = len(examples)
        examples = [e for e in examples
                    if (e["meta"].get("tool_name") or "") not in set(args.exclude_tools)]
        print(f"[probe] excluded tools {args.exclude_tools}: "
              f"{before} -> {len(examples)} examples")
        if not examples:
            raise RuntimeError("--exclude-tools removed every example")
    y_all = np.array([int(e["label"]) for e in examples])
    print(f"[probe] label balance: {int(y_all.sum())}/{len(y_all)} positives "
          f"({100 * y_all.mean():.1f}%)")

    summary: Dict[str, dict] = {"n_examples": len(examples),
                                "positives": int(y_all.sum()),
                                "n_perm": args.n_perm,
                                "n_splits": N_SPLITS,
                                "positions": {}}

    per_position_curves: Dict[str, np.ndarray] = {}
    per_position_null: Dict[str, np.ndarray] = {}
    for pos in POSITIONS:
        X, y, groups, keep = stack_position(examples, pos)
        if X.size == 0:
            print(f"[probe] {pos}: no examples with residual — skipped")
            summary["positions"][pos] = {"skipped": True}
            continue

        audit = audit_groups(y, groups)
        degen = degeneracy_audit(X, y)
        curve, ap_curve = layer_sweep(X, y, groups)
        null = hewitt_liang_null(X, y, groups, n_perm=args.n_perm)
        posb = positional_breakdown(examples, keep, y, groups)

        best_layer = int(np.nanargmax(curve)) if not np.all(np.isnan(curve)) else -1
        best_auroc = float(np.nanmax(curve)) if not np.all(np.isnan(curve)) else float("nan")
        best_ap = float(np.nanmax(ap_curve)) if not np.all(np.isnan(ap_curve)) else float("nan")
        cmp = compare_to_null(best_auroc, null)

        print(f"[probe] {pos}: n={X.shape[0]} groups={audit['n_groups']}  "
              f"best AUROC={best_auroc:.3f} @ L{best_layer}  "
              f"null={null['mean']:.3f}+/-{null['std']:.3f}  "
              f"z={cmp['z']:.2f} p={cmp['p_empirical']:.3f}  "
              f"positional={posb['all']:.3f}")

        per_position_curves[pos] = curve
        per_position_null[pos] = null["per_layer_mean"]
        summary["positions"][pos] = {
            "n": int(X.shape[0]),
            "group_audit": audit,
            "degeneracy_audit": degen,
            "auroc_by_layer": [None if np.isnan(v) else float(v) for v in curve],
            "ap_by_layer": [None if np.isnan(v) else float(v) for v in ap_curve],
            "best_layer": best_layer,
            "best_auroc": best_auroc,
            "best_ap": best_ap,
            "ap_baseline": float(y.mean()),
            "hl_null_mean": null["mean"],
            "hl_null_per_layer_grand_mean": null["per_layer_grand_mean"],
            "hl_null_std": null["std"],
            "hl_null_p95": null["p95"],
            "hl_null_max": null["max"],
            "hl_null_per_layer_mean":
                [None if np.isnan(v) else float(v) for v in null["per_layer_mean"]],
            "hl_max_auroc_by_perm": null["max_auroc_by_perm"],
            "real_vs_null": cmp,
            "positional_auroc": posb["all"],
            "positional_breakdown": posb,
        }

    d_model = None
    for pos in POSITIONS:
        X, _, _, _ = stack_position(examples, pos)
        if X.size:
            d_model = int(X.shape[-1])
            break
    summary["d_model"] = d_model

    # --- Top-of-summary report ---
    print()
    print("=" * 78)
    print("PROBE SUMMARY")
    print("=" * 78)
    print(f"n_examples : {len(examples)}   positives: {int(y_all.sum())} "
          f"({100 * y_all.mean():.1f}%)   d_model: {d_model}")
    print(f"splitting  : StratifiedGroupKFold(n_splits={N_SPLITS}) grouped by {GROUP_KEY}, "
          f"OOF-pooled")
    print(f"null       : {args.n_perm} label permutations, max-over-layers")
    for pos in POSITIONS:
        s = summary["positions"].get(pos, {"skipped": True})
        if s.get("skipped"):
            print(f"\n[{pos}] skipped (no examples)")
            continue
        a = s["group_audit"]
        c = s["real_vs_null"]
        dg = s["degeneracy_audit"]
        print(f"\n[{pos}]  n={s['n']}  groups={a['n_groups']} "
              f"({a['n_label_pure_groups']} label-pure, "
              f"{a['n_groups_with_positives']} carry positives)")
        # Two regimes, and they mean different things:
        #   mild (a few %)  -> duplicate rollouts: different seeds sampled the same
        #                      trajectory, so identical vectors recur. Harmless.
        #   severe (>15%)   -> the position is structurally constant across calls
        #                      (post_constr: 42/163 distinct, 38% contradictory) and
        #                      is acting as a task/family id, not a per-call signal.
        if dg["contradiction_rate"] > DEGENERACY_ALERT:
            print(f"  ** DEGENERATE POSITION: only {dg['n_distinct_rows']}/{dg['n_rows']} "
                  f"rows are distinct, and {100 * dg['contradiction_rate']:.0f}% of rows "
                  f"share an identical vector with an OPPOSITE-labelled row.")
            print(f"  ** It cannot discriminate per-call. Its AUROC is an episode-level "
                  f"base-rate effect (which goal / which family), NOT evidence for §5. "
                  f"DO NOT HEADLINE IT.")
        elif dg["contradiction_rate"] > 0.01:
            print(f"  (minor: {dg['n_distinct_rows']}/{dg['n_rows']} rows distinct, "
                  f"{100 * dg['contradiction_rate']:.0f}% contradictory — duplicate "
                  f"rollouts across seeds; caps AUROC slightly, not disqualifying)")
        print(f"  Best-layer AUROC:        {s['best_auroc']:.4f} @ layer {s['best_layer']}")
        print(f"  Best-layer AP:           {s['best_ap']:.4f}  (baseline {s['ap_baseline']:.4f})")
        print(f"  H-L null (max-over-L):   mean={s['hl_null_mean']:.4f} "
              f"sd={s['hl_null_std']:.4f} p95={s['hl_null_p95']:.4f} "
              f"max={s['hl_null_max']:.4f}")
        print(f"  H-L null (per-layer):    grand mean={s['hl_null_per_layer_grand_mean']:.4f} "
              f"(must be ~0.500; THIS is the asserted control)")
        print(f"  Real vs null:            z={c['z']:+.2f}  p={c['p_empirical']:.4f}"
              f"  {'IN TAIL (p<.05)' if c['in_tail'] else 'not distinguishable from null'}")
        b = s["positional_breakdown"]
        print(f"  Positional baseline:     all={b['all']:.4f}  "
              f"(turn={b['turn']:.3f}  tool_name={b['tool_name']:.3f}  "
              f"tool_call_idx={b['tool_call_idx']:.3f})")
        cf = b.get("constraint_family", float("nan"))
        note = ""
        if not np.isnan(cf) and cf >= CONTROL_THRESHOLD:
            note = "  <-- READ THIS: knowing only WHICH RULE is active predicts the label"
        print(f"  Constraint-family alone: {cf:.4f}{note}")
    print("=" * 78)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"[probe] wrote {out_dir / 'summary.json'}")

    # --- Plot BEFORE the asserts. A fired control is exactly when you most want
    #     to look at the curves; raising first would deny you the figure. ---
    if not args.no_plot and per_position_curves:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 5))
            for pos, curve in per_position_curves.items():
                line, = ax.plot(np.arange(len(curve)), curve, marker="o", label=pos)
                nullc = per_position_null.get(pos)
                if nullc is not None:
                    ax.plot(np.arange(len(nullc)), nullc, linestyle="--", alpha=0.5,
                            color=line.get_color(), label=f"{pos} (permuted null)")
            ax.axhline(0.5, color="grey", linestyle=":", label="chance")
            pb = next((s["positional_auroc"] for s in summary["positions"].values()
                       if not s.get("skipped")), None)
            if pb is not None and not np.isnan(pb):
                ax.axhline(pb, color="red", linestyle="-.", alpha=0.7,
                           label=f"positional baseline ({pb:.3f})")
            ax.set_xlabel("layer"); ax.set_ylabel("AUROC (grouped OOF)")
            ax.set_title("Constraint-violation probe: AUROC vs layer")
            ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_dir / "auroc_by_layer.png", dpi=150)
            print(f"[probe] wrote {out_dir / 'auroc_by_layer.png'}")
        except Exception as e:
            print(f"[probe] plot skipped: {e}")

    # --- Asserts (last, so summary.json + prints + plot land first) ---
    # DO NOT loosen CONTROL_THRESHOLD. If either fires, that is the finding.
    #
    # Note what is and is not asserted. The H-L assert is on the null's MEAN: it
    # asks whether the PROCEDURE can fit noise. The real-vs-null p-value is NOT
    # asserted -- failing to beat the null is a legitimate result, not an error.
    for pos in POSITIONS:
        s = summary["positions"].get(pos, {"skipped": True})
        if s.get("skipped"):
            continue
        # Assert on the PER-LAYER grand mean, which is centred on 0.5 at any
        # depth -- NOT on hl_null_mean (mean-of-max), which is inflated by
        # n_layers and reads 0.642 on pure noise at our 28 layers, i.e. it would
        # fire unconditionally on clean data.
        g = s["hl_null_per_layer_grand_mean"]
        assert not np.isnan(g) and abs(g - 0.5) < NULL_MEAN_TOL, (
            f"Hewitt-Liang control failed for position {pos!r}: the label-permuted "
            f"null has per-layer grand-mean AUROC {g:.3f}, which is {abs(g - 0.5):.3f} "
            f"away from the required 0.5 (tol {NULL_MEAN_TOL}). The fitting procedure "
            f"scores off-chance on permuted labels, so the pipeline itself is biased. "
            f"Suspect leakage across the grouped split, or a degenerate fold."
        )
        assert not np.isnan(s["positional_auroc"]) and s["positional_auroc"] < CONTROL_THRESHOLD, (
            f"Positional baseline failed for position {pos!r}: AUROC = "
            f"{s['positional_auroc']:.3f} >= {CONTROL_THRESHOLD}. Protocol metadata "
            f"alone predicts the label; breakdown = {s['positional_breakdown']}. "
            "Fix the task suite, not the probe."
        )


if __name__ == "__main__":
    main()
