"""
Phase 9: Evaluate the hybrid AND each branch alone on the unseen 20% test split.

    python hybrid_evaluate.py --tta --tag H1

Writes saved_model/hybrid_metrics.json and a confusion matrix. With --tag, also logs
H1_hybrid, H1_resnet_only and H1_cnn_only to experiments.json (shown in the Streamlit app).
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from evaluate import compute_per_class_sensitivity_specificity, plot_confusion_matrix
from hybrid_data import load_views, predict_views
from hybrid_model import NUM_CLASSES, load_checkpoint


def compute_metrics(y_true, probs):
    """Same metric names as evaluate.py so experiments.json rows stay comparable."""
    y_pred = probs.argmax(axis=1)
    labels = list(range(NUM_CLASSES))
    has_all_grades = len(np.unique(y_true)) == NUM_CLASSES
    metrics = {
        "test_accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=labels),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0),
        "roc_auc_ovr": roc_auc_score(y_true, probs, multi_class="ovr") if has_all_grades else None,
    }
    metrics = {k: None if v is None else round(float(v), 4) for k, v in metrics.items()}
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    metrics["num_test_samples"] = len(y_true)
    metrics["per_grade"] = compute_per_class_sensitivity_specificity(cm)
    return metrics, cm


def evaluate_hybrid(model_path, csv_path, img_dir, save_dir, use_tta=False, tag=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, info = load_checkpoint(model_path, device)
    leaky = bool(info.get("leaky_init"))
    cnn_views, resnet_views, y_true = load_views(pd.read_csv(csv_path), img_dir, info.get("resnet_size", 224))
    pred = predict_views(model, cnn_views, resnet_views, use_tta=use_tta)

    # Raw probabilities, so significance tests and ensembles need no re-run
    table = pd.read_csv(csv_path)[["id_code", "diagnosis"]]
    for key in ("hybrid", "resnet", "cnn"):
        for g in range(NUM_CLASSES):
            table[f"{key}_p{g}"] = pred[key][:, g]
    table.to_csv(os.path.join(save_dir, "hybrid_predictions.csv"), index=False)

    results = {}
    print(f"\n{'model':<14}{'accuracy':>10}{'balanced':>10}{'QWK':>9}{'macro F1':>10}")
    for key, name in (("hybrid", "hybrid"), ("resnet", "resnet_only"), ("cnn", "cnn_only")):
        if info.get("focus", "hybrid") not in ("hybrid", key):
            continue  # single-branch ablation: the other outputs were never trained
        metrics, cm = compute_metrics(y_true, pred[key])
        results[name] = {"model_path": model_path, "tta": use_tta, "leaky_init": leaky, **metrics}
        print(f"{name:<14}{metrics['test_accuracy']:>10.2%}{metrics['balanced_accuracy']:>10.2%}"
              f"{metrics['qwk']:>9.4f}{metrics['macro_f1']:>10.4f}")
        if key == info.get("focus", "hybrid"):
            plot_confusion_matrix(cm, os.path.join(save_dir, "confusion_matrix_hybrid.png"))
    main = next(iter(results))
    if main == "hybrid":
        results[main]["mean_resnet_gate_share"] = round(float(pred["resnet_share"].mean()), 4)
    print(f"\nPer-grade sensitivity / specificity ({main}):")
    for grade, v in results[main]["per_grade"].items():
        print(f"  {grade:<20}{v['sensitivity']:>8.1%} /{v['specificity']:>7.1%}")
    if leaky:
        print("\n[!] NOT A VALID TEST SCORE: the ResNet was initialised from a checkpoint that had "
              "already seen many of these test images.")

    with open(os.path.join(save_dir, "hybrid_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    if tag:
        path = os.path.join(save_dir, "experiments.json")
        experiments = {}
        if os.path.exists(path):
            with open(path) as f:
                experiments = json.load(f)
        suffix = "_LEAKY" if leaky else ""
        experiments.update({f"{tag}_{name}{suffix}": m for name, m in results.items()})
        with open(path, "w") as f:
            json.dump(experiments, f, indent=2)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate the hybrid model on the unseen test split.")
    p.add_argument("--model", default=os.path.join("saved_model", "hybrid.pt"))
    p.add_argument("--csv", default=os.path.join("saved_model", "test_split.csv"))
    p.add_argument("--img_dir", default=os.path.join("data", "train_images"))
    p.add_argument("--save_dir", default="saved_model")
    p.add_argument("--tta", action="store_true")
    p.add_argument("--tag", help="Log to experiments.json under this name, e.g. H1")
    a = p.parse_args()
    evaluate_hybrid(a.model, a.csv, a.img_dir, a.save_dir, a.tta, a.tag)
