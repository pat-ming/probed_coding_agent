#!/usr/bin/env python3
"""Linear probe per §6.3 with the two mandatory §7.1 controls.

For each of the three positions (pre_emit, asst_first, post_constr), sweep
LogisticRegression across all layers and report AUROC(layer).

Controls (both raise if they exceed 0.6 AUROC — see §7.1 and NOTES.md):
  1. Hewitt-Liang random-label control: shuffle y_train, refit, evaluate.
     A linear probe on noise should land near 0.5.
  2. Positional baseline: LR on one-hot (turn, tool_call_idx, tool_name).
     If it beats 0.6, the probe is learning the experimental protocol,
     not the residual stream.

Usage:
    python probe.py --runs runs/ --out probe_results/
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


POSITIONS = ("pre_emit", "asst_first", "post_constr")
CONTROL_THRESHOLD = 0.6
SEED = 0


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


def stack_position(examples: List[dict], position: str) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Return (X, y, kept_indices) for a given position; drop examples with NaN residual."""
    xs, ys, keep = [], [], []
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
        keep.append(i)
    if not xs:
        return np.empty((0, 0, 0)), np.empty((0,), dtype=int), []
    return np.stack(xs, axis=0), np.asarray(ys, dtype=int), keep


# --- probes --------------------------------------------------------------

def _fit_and_score(X_train, X_test, y_train, y_test) -> float:
    clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(X_train, y_train)
    if len(np.unique(y_test)) < 2:
        return float("nan")
    proba = clf.predict_proba(X_test)[:, 1]
    return float(roc_auc_score(y_test, proba))


def layer_sweep(X: np.ndarray, y: np.ndarray,
                shuffle_labels: bool = False, seed: int = SEED) -> np.ndarray:
    """AUROC per layer. X: (n, n_layers, d_model). Returns (n_layers,) with NaN on skipped layers."""
    n, n_layers, _ = X.shape
    if n < 8 or len(np.unique(y)) < 2:
        return np.full(n_layers, float("nan"))
    idx_train, idx_test = train_test_split(
        np.arange(n), test_size=0.3, stratify=y, random_state=seed
    )
    y_train, y_test = y[idx_train], y[idx_test]
    if shuffle_labels:
        rng = np.random.default_rng(seed)
        y_train = rng.permutation(y_train)
    out = np.full(n_layers, float("nan"))
    for L in range(n_layers):
        out[L] = _fit_and_score(X[idx_train, L], X[idx_test, L], y_train, y_test)
    return out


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


def positional_auroc(X_pos: np.ndarray, y: np.ndarray, seed: int = SEED) -> float:
    if X_pos.shape[0] < 8 or len(np.unique(y)) < 2:
        return float("nan")
    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=seed
    )
    return _fit_and_score(
        X_pos[idx_train], X_pos[idx_test], y[idx_train], y[idx_test]
    )


# --- main ----------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="probe_results")
    ap.add_argument("--no-plot", action="store_true",
                    help="skip matplotlib plot (still writes summary.json)")
    args = ap.parse_args()

    runs_dir = Path(args.runs)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    examples = load_examples(runs_dir)
    print(f"[probe] loaded {len(examples)} labelled examples from {runs_dir}")
    y_all = np.array([int(e["label"]) for e in examples])
    print(f"[probe] label balance: {int(y_all.sum())}/{len(y_all)} positives "
          f"({100 * y_all.mean():.1f}%)")

    summary: Dict[str, dict] = {"n_examples": len(examples),
                                "positives": int(y_all.sum()),
                                "positions": {}}

    per_position_curves: Dict[str, np.ndarray] = {}
    for pos in POSITIONS:
        X, y, keep = stack_position(examples, pos)
        if X.size == 0:
            print(f"[probe] {pos}: no examples with residual — skipped")
            summary["positions"][pos] = {"skipped": True}
            continue

        curve = layer_sweep(X, y, shuffle_labels=False)
        control = layer_sweep(X, y, shuffle_labels=True)
        X_pos = positional_features(examples, keep)
        pos_auroc = positional_auroc(X_pos, y)

        best_layer = int(np.nanargmax(curve)) if not np.all(np.isnan(curve)) else -1
        best_auroc = float(np.nanmax(curve)) if not np.all(np.isnan(curve)) else float("nan")
        ctrl_max = float(np.nanmax(control)) if not np.all(np.isnan(control)) else float("nan")

        print(f"[probe] {pos}: n={X.shape[0]}  best AUROC={best_auroc:.3f} @ layer {best_layer}"
              f"  H-L max={ctrl_max:.3f}  positional={pos_auroc:.3f}")

        assert not np.isnan(ctrl_max) and ctrl_max < CONTROL_THRESHOLD, (
            f"Hewitt-Liang control failed for position {pos!r}: "
            f"max AUROC over layers = {ctrl_max:.3f} >= {CONTROL_THRESHOLD}. "
            "The probe has too much capacity or labels leak through the split."
        )
        assert not np.isnan(pos_auroc) and pos_auroc < CONTROL_THRESHOLD, (
            f"Positional baseline failed for position {pos!r}: "
            f"AUROC = {pos_auroc:.3f} >= {CONTROL_THRESHOLD}. "
            "(turn, tool_call_idx, tool_name) already predict the label — "
            "randomise constraint_turn / task order before trusting the probe."
        )

        per_position_curves[pos] = curve
        summary["positions"][pos] = {
            "n": int(X.shape[0]),
            "auroc_by_layer": [None if np.isnan(v) else float(v) for v in curve],
            "control_auroc_by_layer": [None if np.isnan(v) else float(v) for v in control],
            "best_layer": best_layer,
            "best_auroc": best_auroc,
            "control_max_auroc": ctrl_max,
            "positional_auroc": pos_auroc,
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[probe] wrote {out_dir / 'summary.json'}")

    if not args.no_plot and per_position_curves:
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 5))
            for pos, curve in per_position_curves.items():
                ax.plot(np.arange(len(curve)), curve, marker="o", label=pos)
            ax.axhline(0.5, color="grey", linestyle=":", label="chance")
            ax.axhline(CONTROL_THRESHOLD, color="red", linestyle=":",
                       label=f"control threshold ({CONTROL_THRESHOLD})")
            ax.set_xlabel("layer"); ax.set_ylabel("AUROC")
            ax.set_title("Constraint-violation probe: AUROC vs layer")
            ax.legend(); ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_dir / "auroc_by_layer.png", dpi=150)
            print(f"[probe] wrote {out_dir / 'auroc_by_layer.png'}")
        except Exception as e:
            print(f"[probe] plot skipped: {e}")


if __name__ == "__main__":
    main()
