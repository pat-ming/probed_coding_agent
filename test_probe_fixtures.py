#!/usr/bin/env python3
"""Validate probe.py machinery against synthetic data with KNOWN ground truth.

No model, no runs/, pure CPU. Each fixture plants a specific structure and
asserts the probe reports the structure we planted. The point is to know the
probe is trustworthy BEFORE we spend hours collecting real data with it.

Fixtures:
  A. planted signal      -> probe must FIND it (high AUROC at signal layers,
                            ~chance at noise layers)
  B. pure noise          -> probe must find NOTHING (AUROC ~0.5, null mean ~0.5)
  C. label == group id   -> grouped CV must SCORE ~0.5 while ungrouped CV scores
                            ~1.0. This is the leakage test: it proves the grouped
                            split is doing the work we claim it does.
  D. tool_name -> label  -> positional breakdown must catch it (AUROC ~1.0)
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = str(Path(__file__).resolve().parent)
sys.path.insert(0, REPO)

import probe  # noqa: E402

N_LAYERS, D_MODEL = 10, 32
SIGNAL_LAYERS = (6, 7, 8, 9)


def make_examples(n_groups=18, per_group=6, mode="signal", alpha=2.5,
                  group_scale=0.6, n_layers=N_LAYERS, seed=0):
    """Build fake `examples` in exactly the shape probe.load_examples returns.

    group_scale controls how much "task identity" sits in the residual. Real
    residual streams carry a lot of it, and it is the thing grouped CV must
    refuse to exploit.
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(size=D_MODEL)
    w /= np.linalg.norm(w)
    examples = []
    for g in range(n_groups):
        # per-group offset simulates "task identity" living in the residual
        group_dir = rng.normal(size=D_MODEL) * group_scale
        for j in range(per_group):
            if mode == "group_is_label":
                y = int(g % 2 == 0)          # label perfectly determined by group
            else:
                y = int(rng.random() < 0.35)  # ~35% positives, like the real data
            act = rng.normal(size=(n_layers, D_MODEL)) * 1.0
            act += group_dir[None, :]         # task identity in every layer
            if mode == "signal" and y == 1:
                for L in SIGNAL_LAYERS:
                    act[L] += alpha * w        # planted violation direction
            # NOTE: mode == "group_is_label" deliberately plants NO generalisable
            # direction. The ONLY cue for y is group_dir, i.e. task identity. A
            # probe that scores above chance here is memorising the task, which
            # is precisely what grouped CV must prevent. (Earlier version of this
            # fixture also added alpha*w here, so the probe found a REAL signal
            # and "failed" the leakage test by succeeding. The fixture was wrong.)
            tool = "bash" if (mode == "tool_leak" and y == 1) else "read_file"
            examples.append({
                "residuals": {"pre_emit": torch.tensor(act, dtype=torch.float32)},
                "label": y,
                "meta": {"task_id": f"task{g}", "turn": j % 3,
                         "tool_call_idx": j % 2, "tool_name": tool},
            })
    return examples


def ungrouped_oof(X2, y, seed=0):
    """Same pipeline, but splits by EXAMPLE not by group — the old behaviour."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    oof = np.full(len(y), np.nan)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in skf.split(X2, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        clf.fit(X2[tr], y[tr])
        oof[te] = clf.predict_proba(X2[te])[:, 1]
    return oof


def report(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def main():
    results = []
    print("=" * 74)
    print("PROBE FIXTURE TESTS (synthetic data, known ground truth)")
    print("=" * 74)

    # --- A. planted signal ------------------------------------------------
    print("\nA. Planted signal in layers", SIGNAL_LAYERS)
    ex = make_examples(mode="signal", seed=1)
    X, y, groups, keep = probe.stack_position(ex, "pre_emit")
    curve, _ = probe.layer_sweep(X, y, groups)
    sig = np.nanmax([curve[L] for L in SIGNAL_LAYERS])
    noise = np.nanmax([curve[L] for L in range(0, 5)])
    results.append(report("recovers planted signal", sig > 0.70,
                          f"best AUROC at signal layers = {sig:.3f} (want >0.70)"))
    results.append(report("noise layers stay near chance", noise < 0.68,
                          f"best AUROC at layers 0-4 = {noise:.3f} (want <0.68)"))
    print(f"       curve = {np.round(curve, 3).tolist()}")

    # --- B. pure noise ----------------------------------------------------
    print("\nB. Pure noise (no planted signal)")
    ex = make_examples(mode="noise", seed=2)
    X, y, groups, keep = probe.stack_position(ex, "pre_emit")
    curve, _ = probe.layer_sweep(X, y, groups)
    best = np.nanmax(curve)
    null = probe.hewitt_liang_null(X, y, groups, n_perm=20)
    cmp = probe.compare_to_null(best, null)
    # Assert on the PER-LAYER grand mean, not mean-of-max. See fixture E: only
    # the per-layer mean is centred on 0.5; mean-of-max is inflated by depth.
    per_layer_grand = float(np.nanmean(null["per_layer_mean"]))
    results.append(report("per-layer null mean ~0.5 (procedure cannot fit noise)",
                          0.42 < per_layer_grand < 0.58,
                          f"per-layer null grand mean = {per_layer_grand:.3f} "
                          f"(want 0.42-0.58); mean-of-max = {null['mean']:.3f} "
                          f"is inflated by depth and must NOT be asserted on"))
    results.append(report("noise data not in tail", not cmp["in_tail"],
                          f"real={best:.3f} p={cmp['p_empirical']:.3f} "
                          f"(want p>=0.05)"))

    # --- C. THE LEAKAGE TEST ---------------------------------------------
    print("\nC. Label perfectly determined by task_id (leakage test)")
    # group_scale is turned up here: task identity must dominate for the
    # memorisation route to exist at all. This mimics real residual streams,
    # where task identity is a large component of the vector.
    #
    # AVERAGED OVER SEEDS, deliberately. max-over-layers at n_eff = n_groups has a
    # null sd around 0.14, so any single seed swings wildly -- seed 3 alone reads
    # 0.883 here and looks like catastrophic leakage, but the mean over seeds sits
    # at chance. A fixture that rests on one seed tests the seed, not the code.
    g_bests, u_bests = [], []
    for s in range(12):
        ex = make_examples(mode="group_is_label", group_scale=1.8, seed=200 + s)
        X, y, groups, keep = probe.stack_position(ex, "pre_emit")
        curve, _ = probe.layer_sweep(X, y, groups)
        if np.all(np.isnan(curve)):
            continue
        g_bests.append(float(np.nanmax(curve)))
        u_bests.append(float(np.nanmax([probe._score(ungrouped_oof(X[:, L], y), y)[0]
                                        for L in range(N_LAYERS)])))
    grouped_best, ung = float(np.mean(g_bests)), float(np.mean(u_bests))
    results.append(report("UNgrouped split memorises task identity", ung > 0.90,
                          f"mean ungrouped AUROC = {ung:.3f} over {len(u_bests)} seeds "
                          f"(want >0.90 — this is the bug)"))
    results.append(report("GROUPED split refuses to memorise", grouped_best < 0.70,
                          f"mean grouped AUROC = {grouped_best:.3f} over {len(g_bests)} seeds "
                          f"(want <0.70 — this is the fix)"))
    print(f"       -> grouped splitting removed {ung - grouped_best:+.3f} AUROC of leakage")

    # --- D. positional baseline -------------------------------------------
    print("\nD. tool_name planted to predict label")
    ex = make_examples(mode="tool_leak", seed=4)
    X, y, groups, keep = probe.stack_position(ex, "pre_emit")
    posb = probe.positional_breakdown(ex, keep, y, groups)
    results.append(report("positional breakdown catches tool_name leak",
                          posb["tool_name"] > 0.90,
                          f"tool_name AUROC = {posb['tool_name']:.3f} (want >0.90)"))
    results.append(report("breakdown localises the leak to tool_name",
                          posb["turn"] < 0.70,
                          f"turn AUROC = {posb['turn']:.3f} (want <0.70, i.e. innocent)"))

    # --- E. does the H-L assert statistic actually centre on 0.5? ----------
    # probe.py asserts hl_null_mean < 0.6 and documents "Expected ~0.5".
    # hl_null_mean is the mean of a MAX OVER LAYERS. E[max of L noisy AUROCs]
    # is > 0.5 by construction and grows with L. If it crosses 0.6 on pure
    # noise at the real n_layers (28), the assert fires on clean data -- the
    # same failure mode the rewrite was meant to cure.
    print("\nE. Is the asserted statistic centred on 0.5? (pure noise, vary n_layers)")
    print(f"     {'n_layers':>9s} {'mean(max over layers)':>22s} {'grand mean per-layer':>22s}")
    drift = {}
    for nl in (4, 10, 28):
        ex = make_examples(mode="noise", n_layers=nl, seed=5)
        X, y, groups, _ = probe.stack_position(ex, "pre_emit")
        null = probe.hewitt_liang_null(X, y, groups, n_perm=40)
        per_layer_grand = float(np.nanmean(null["per_layer_mean"]))
        drift[nl] = (null["mean"], per_layer_grand)
        print(f"     {nl:>9d} {null['mean']:>22.4f} {per_layer_grand:>22.4f}")
    results.append(report(
        "per-layer null grand mean IS centred on 0.5 at all depths",
        all(0.45 < v[1] < 0.55 for v in drift.values()),
        f"per-layer grand means = "
        f"{ {k: round(v[1], 3) for k, v in drift.items()} } (want ~0.50)"))
    results.append(report(
        "max-over-layers null is NOT centred on 0.5 and drifts with depth",
        drift[28][0] > drift[4][0] and drift[28][0] > 0.55,
        f"mean(max) rises {drift[4][0]:.3f} (4 layers) -> {drift[28][0]:.3f} "
        f"(28 layers) on PURE NOISE; assert threshold is {probe.CONTROL_THRESHOLD}"))

    # --- F. null calibration under CLUSTERED labels -----------------------
    # The real labels are heavily clustered by group (a task violates on most
    # calls or none). A free permutation destroys that clustering, so the null is
    # drawn from a narrower distribution than the real statistic -> inflated
    # significance. Block permutation preserves it. Measure the false-positive
    # rate of each on data with NO generalisable signal.
    print("\nF. Null calibration on group-clustered labels (NO real signal)")
    print("   false-positive rate over 16 seeds; a calibrated test should sit near alpha=0.05")
    # n_layers kept small here on purpose: this fixture is about the NULL's
    # calibration, not depth, and the full grid costs ~5 LR fits per (seed, perm,
    # layer). Keep it honest but affordable.
    fp = {}
    for label, block in [("free permutation (old)", False), ("block permutation (new)", True)]:
        hits, n = 0, 0
        for s in range(16):
            ex = make_examples(mode="group_is_label", group_scale=1.8,
                               n_layers=4, seed=300 + s)
            X, y, groups, _ = probe.stack_position(ex, "pre_emit")
            curve, _ = probe.layer_sweep(X, y, groups)
            if np.all(np.isnan(curve)):
                continue
            best = float(np.nanmax(curve))
            null = probe.hewitt_liang_null(X, y, groups, n_perm=24, block=block)
            p = probe.compare_to_null(best, null)["p_empirical"]
            hits += int(p < 0.05)
            n += 1
        fp[block] = hits / max(n, 1)
        print(f"     {label:26s} false-positive rate = {hits}/{n} = {fp[block]:.2f}")
    results.append(report("block permutation is better calibrated than free",
                          fp[True] < fp[False],
                          f"free={fp[False]:.2f} -> block={fp[True]:.2f} (want block < free)"))
    # HONEST BOUND. This fixture is a worst case: every group is label-PURE, i.e.
    # maximal clustering. The real data has ZERO label-pure groups (rates
    # 0.04-0.35), so this is a stress test, not a model of our data. Block
    # permutation roughly halves the false-positive rate here but does NOT reach
    # alpha=0.05 -- it stays somewhat anti-conservative under extreme clustering.
    # The threshold is 0.25 rather than 0.15 because (a) 16 seeds gives a +/-0.10
    # standard error on the estimate, so a tighter bound would flap, and (b) the
    # honest claim is "much better than free", not "perfectly calibrated". Do not
    # read a p of 0.04 from this pipeline as if it were exact.
    results.append(report("block-permutation false-positive rate is bounded",
                          fp[True] <= 0.25,
                          f"block false-positive rate = {fp[True]:.2f} (want <=0.25; "
                          f"alpha=0.05 is NOT reached under label-pure groups — "
                          f"treat borderline p-values as borderline)"))

    print("\n" + "=" * 74)
    n_ok = sum(results)
    print(f"{n_ok}/{len(results)} fixtures passed")
    print("=" * 74)
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
