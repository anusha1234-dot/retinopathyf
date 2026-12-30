"""
Phase 9: Is the hybrid really better than one network alone, or is it luck?

    python hybrid_compare.py --runs runs --seeds 42 1 2 --out saved_model/deepdrid_comparison.json

Expects evaluated runs in <runs>/{hybrid,resnet,cnn}_s<seed>/ (hybrid_train.py --focus ... --seed ...).
Reports mean +/- standard deviation over seeds, then a paired bootstrap of the QWK difference.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

NAMES = {"hybrid": "hybrid", "resnet": "resnet_only", "cnn": "cnn_only"}
METRICS = ("test_accuracy", "balanced_accuracy", "qwk", "macro_f1", "roc_auc_ovr")


def qwk(y, pred):
    return cohen_kappa_score(y, pred, weights="quadratic", labels=[0, 1, 2, 3, 4])


def bootstrap_difference(y, pred_a, pred_b, patients, n=2000, seed=0):
    """95% interval of QWK(a) - QWK(b), resampling whole patients."""
    # WHY patients, not photos? Four photos of one patient are not independent evidence;
    # treating them as such would make the interval look falsely narrow.
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(patients == p) for p in np.unique(patients)]
    diffs = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        diffs.append(qwk(y[idx], pred_a[idx]) - qwk(y[idx], pred_b[idx]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"difference": round(qwk(y, pred_a) - qwk(y, pred_b), 4),
            "ci95": [round(float(low), 4), round(float(high), 4)],
            "significant": bool(low > 0 or high < 0)}


def compare(runs, seeds, out):
    summary, averaged = {}, {}
    for kind, name in NAMES.items():
        rows, probs = [], []
        for seed in seeds:
            folder = os.path.join(runs, f"{kind}_s{seed}")
            with open(os.path.join(folder, "hybrid_metrics.json")) as f:
                rows.append(json.load(f)[name])
            table = pd.read_csv(os.path.join(folder, "hybrid_predictions.csv"))
            probs.append(table[[f"{kind}_p{g}" for g in range(5)]].to_numpy())
        summary[name] = {m: {"mean": round(float(np.mean([r[m] for r in rows])), 4),
                             "std": round(float(np.std([r[m] for r in rows], ddof=1)), 4),
                             "per_seed": [r[m] for r in rows]} for m in METRICS}
        summary[name]["mean_sensitivity"] = {
            g: round(float(np.mean([r["per_grade"][g]["sensitivity"] for r in rows])), 4)
            for g in rows[0]["per_grade"]}
        averaged[kind] = np.mean(probs, axis=0).argmax(axis=1)
    y = table["diagnosis"].to_numpy()
    patients = table["id_code"].astype(str).str.split("_").str[0].to_numpy()
    summary["qwk_difference_of_seed_averaged_models"] = {
        f"hybrid_minus_{NAMES[k]}": bootstrap_difference(y, averaged["hybrid"], averaged[k], patients)
        for k in ("resnet", "cnn")}
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    for name in NAMES.values():
        print(f"{name:<13}" + "  ".join(
            f"{m} {summary[name][m]['mean']:.4f}+/-{summary[name][m]['std']:.4f}" for m in METRICS))
        print("   sensitivity", summary[name]["mean_sensitivity"])
    print(json.dumps(summary["qwk_difference_of_seed_averaged_models"], indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Compare hybrid vs single-branch runs across seeds.")
    p.add_argument("--runs", default="runs")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    p.add_argument("--out", default=os.path.join("saved_model", "deepdrid_comparison.json"))
    a = p.parse_args()
    compare(a.runs, a.seeds, a.out)
