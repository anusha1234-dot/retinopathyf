"""
Phase 5 (E1 + TTA): Evaluate any CNN checkpoint on the strictly unseen 20% Test Set.

What this script does:
1. Loads a saved model (default: saved_model/dr_cnn.h5) and saved_model/test_split.csv.
2. Optionally uses Test-Time Augmentation (--tta) to average predictions over 4 views
   (original, horizontal flip, +10 deg, -10 deg) with zero extra parameters.
3. Computes medical screening metrics:
   - Overall Accuracy & Balanced Accuracy (Macro Sensitivity)
   - Quadratic Weighted Kappa (QWK)
   - Per-class Sensitivity (Recall), Specificity, and F1-score
   - Macro ROC-AUC (One-vs-Rest)
4. Saves Confusion Matrix, Training Curves, metrics.json, and appends to experiments.json.
"""

import argparse
import json
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from preprocess import IMG_SIZE, preprocess_image

SAVE_DIR = "saved_model"
DEFAULT_MODEL_PATH = os.path.join(SAVE_DIR, "dr_cnn.h5")
TEST_SPLIT_PATH = os.path.join(SAVE_DIR, "test_split.csv")
HISTORY_PATH = os.path.join(SAVE_DIR, "history.json")
METRICS_PATH = os.path.join(SAVE_DIR, "metrics.json")
EXPERIMENTS_PATH = os.path.join(SAVE_DIR, "experiments.json")
IMG_DIR = os.path.join("data", "train_images")

GRADE_NAMES = [
    "0 - No DR",
    "1 - Mild",
    "2 - Moderate",
    "3 - Severe",
    "4 - Proliferative",
]


def load_test_data(csv_path=TEST_SPLIT_PATH, img_dir=IMG_DIR):
    """Load the unseen 20% test split (or any labeled CSV with id_code/image_path & diagnosis)."""
    if os.path.exists(csv_path):
        test_df = pd.read_csv(csv_path)
    else:
        full_df = pd.read_csv(os.path.join("data", "train.csv"))
        _, test_df = train_test_split(
            full_df, test_size=0.20, stratify=full_df["diagnosis"], random_state=42
        )

    images, labels = [], []
    for row in test_df.itertuples(index=False):
        if hasattr(row, "image_path") and os.path.exists(str(row.image_path)):
            img_path = str(row.image_path)
        else:
            img_path = os.path.join(img_dir, f"{row.id_code}.png")

        if os.path.exists(img_path):
            images.append(preprocess_image(img_path, size=IMG_SIZE))
            labels.append(int(row.diagnosis))

    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int32)


def rotate_batch(x_batch, angle):
    """Rotate every image in a normalized [0, 1] batch by `angle` degrees."""
    h, w = x_batch.shape[1], x_batch.shape[2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = np.empty_like(x_batch)
    for i, img in enumerate(x_batch):
        rotated[i] = cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return rotated


def predict_probs(model, x_data, batch_size=32, use_tta=False):
    """Predict class probabilities, optionally averaging 4 TTA views (0 extra params)."""
    # View 1: Original preprocessed image
    probs = model.predict(x_data, batch_size=batch_size, verbose=0)
    if not use_tta:
        return probs

    # WHY TTA (Test-Time Augmentation)?
    # A single unseen photo can be slightly tilted or mirrored compared to training images.
    # HOW: Flip horizontally (x[:, :, ::-1, :] reverses column axis) and rotate +/-10 deg,
    # then average all 4 softmax outputs to get a steadier, higher-QWK prediction with 0 new weights.
    probs_flip = model.predict(x_data[:, :, ::-1, :], batch_size=batch_size, verbose=0)
    probs_rot_pos = model.predict(rotate_batch(x_data, 10), batch_size=batch_size, verbose=0)
    probs_rot_neg = model.predict(rotate_batch(x_data, -10), batch_size=batch_size, verbose=0)
    return (probs + probs_flip + probs_rot_pos + probs_rot_neg) / 4.0


def compute_per_class_sensitivity_specificity(cm):
    """Return per-grade sensitivity (recall) and specificity from a 5x5 confusion matrix."""
    total = cm.sum()
    results = {}
    for grade, name in enumerate(GRADE_NAMES):
        # HOW we read a 5x5 confusion matrix for one grade:
        # Row `grade` = actual cases of this grade; Column `grade` = predicted cases of this grade.
        tp = int(cm[grade, grade])                 # True Positives: actual == predicted
        fn = int(cm[grade, :].sum() - tp)          # False Negatives: missed cases of this grade
        fp = int(cm[:, grade].sum() - tp)          # False Positives: other grades mislabeled as this grade
        tn = int(total - (tp + fn + fp))           # True Negatives: correctly excluded non-members
        # WHY both metrics in medical screening?
        # Sensitivity = TP/(TP+FN) measures "how many sick eyes did we catch?"
        # Specificity = TN/(TN+FP) measures "how well did we avoid false alarms?"
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        results[name] = {
            "sensitivity": round(float(sensitivity), 4),
            "specificity": round(float(specificity), 4),
        }
    return results


def plot_confusion_matrix(cm, save_path):
    """Plot and save a clear 5x5 confusion matrix."""
    # HOW to read a Confusion Matrix:
    # - Rows = Actual (true) DR grade; Columns = Predicted DR grade by the CNN.
    # - Diagonal cells (i == j, dark blue) = correct predictions.
    # - Off-diagonal cells (i != j) = mistakes (near diagonal = off by 1 grade; far = big error).
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(GRADE_NAMES)),
        yticks=np.arange(len(GRADE_NAMES)),
        xticklabels=GRADE_NAMES,
        yticklabels=GRADE_NAMES,
        title="Confusion Matrix (20% Unseen Test Set)",
        ylabel="Actual Grade",
        xlabel="Predicted Grade",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_training_curves(history_path, save_path):
    """Plot Accuracy and Loss curves from saved_model/history.json."""
    if not os.path.exists(history_path):
        print(f"[!] Training history not found at {history_path}; skipping curve plot.")
        return

    with open(history_path, "r") as f:
        history = json.load(f)

    epochs = range(1, len(history["accuracy"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, history["accuracy"], label="Train Accuracy", marker="o", markersize=3)
    ax1.plot(epochs, history["val_accuracy"], label="Validation Accuracy", marker="o", markersize=3)
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["loss"], label="Train Loss", marker="o", markersize=3)
    ax2.plot(epochs, history["val_loss"], label="Validation Loss", marker="o", markersize=3)
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def evaluate_model(model_path=DEFAULT_MODEL_PATH, csv_path=TEST_SPLIT_PATH, use_tta=False, save_outputs=True, tag=None):
    """Evaluate a saved CNN checkpoint and return the full metrics dictionary."""
    if not os.path.exists(model_path):
        print(f"[!] Model not found at: {model_path}")
        return None

    # WHY compile=False? We only run inference here, so we don't need the custom Focal Loss
    # function registered at load time—making evaluation work on any .h5 checkpoint.
    # Imported here so hybrid_evaluate.py can reuse this file's helpers without TensorFlow.
    from tensorflow.keras.models import load_model

    print(f"Loading model: {model_path} (TTA={'ON' if use_tta else 'OFF'})")
    model = load_model(model_path, compile=False)
    x_test, y_true = load_test_data(csv_path=csv_path)
    print(f"Evaluating on {len(x_test)} unseen images...")

    # HOW np.argmax(probs, axis=1) works: converts each 5-probability row into the winning grade index (0..4).
    probs = predict_probs(model, x_test, batch_size=32, use_tta=use_tta)
    y_pred = np.argmax(probs, axis=1)

    # WHY Balanced Accuracy & QWK alongside Accuracy?
    # - Overall Accuracy can look high just by predicting majority Grade 0.
    # - Balanced Accuracy averages recall equally across all 5 grades.
    # - QWK (Quadratic Weighted Kappa) penalizes errors by distance^2 (confusing 0 vs 4 hurts 16x more than 1 vs 2).
    test_acc = float(accuracy_score(y_true, y_pred))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))
    qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    sens_spec = compute_per_class_sensitivity_specificity(cm)

    # WHY Macro One-vs-Rest ROC-AUC? Checks whether the model's predicted probabilities rank
    # true positives higher than negatives across all thresholds, independent of argmax cutoff.
    try:
        roc_auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        roc_auc = None  # Occurs only if a small test subset is missing one of the 5 grades

    report = classification_report(
        y_true, y_pred, labels=[0, 1, 2, 3, 4], target_names=GRADE_NAMES, zero_division=0
    )

    print("\n================ EVALUATION RESULTS ================")
    print(f"Test Accuracy            : {test_acc * 100:.2f}%")
    print(f"Balanced Accuracy        : {balanced_acc * 100:.2f}%")
    print(f"Quadratic Weighted Kappa : {qwk:.4f}")
    print(f"Weighted F1 / Macro F1   : {weighted_f1:.4f} / {macro_f1:.4f}")
    if roc_auc is not None:
        print(f"Macro ROC-AUC (OvR)      : {roc_auc:.4f}")
    print("\nPer-Grade Sensitivity & Specificity:")
    for name, vals in sens_spec.items():
        print(f"  {name:<20} Sensitivity: {vals['sensitivity']*100:5.1f}% | Specificity: {vals['specificity']*100:5.1f}%")
    print("\nClassification Report:")
    print(report)

    metrics = {
        "model_path": model_path,
        "tta": use_tta,
        "test_accuracy": round(test_acc, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "qwk": round(qwk, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "roc_auc_ovr": round(roc_auc, 4) if roc_auc is not None else None,
        "num_test_samples": int(len(y_true)),
        "per_grade": sens_spec,
    }

    if save_outputs:
        os.makedirs(SAVE_DIR, exist_ok=True)
        cm_path = os.path.join(SAVE_DIR, "confusion_matrix.png")
        curves_path = os.path.join(SAVE_DIR, "training_curves.png")
        plot_confusion_matrix(cm, cm_path)
        plot_training_curves(HISTORY_PATH, curves_path)

        with open(METRICS_PATH, "w") as f:
            json.dump(metrics, f, indent=2)

        # WHY log by experiment tag (E1, E2, E5, E6)?
        # Each tag records one controlled change in saved_model/experiments.json so we can prove
        # step-by-step improvement:
        #   E1_baseline       = original cnn_v1 baseline on the fixed 20% test split
        #   E2_adaptive       = cnn_v2 with auto-crop + domain aug + Focal Loss + ReduceLROnPlateau
        #   E2_adaptive_tta   = cnn_v2 + 4-view Test-Time Augmentation
        #   E5 / E6           = continual adaptation with Experience Replay / Replay + EWC
        if tag:
            experiments = {}
            if os.path.exists(EXPERIMENTS_PATH):
                with open(EXPERIMENTS_PATH, "r") as f:
                    experiments = json.load(f)
            experiments[tag] = metrics
            with open(EXPERIMENTS_PATH, "w") as f:
                json.dump(experiments, f, indent=2)
            print(f"[OK] Logged experiment '{tag}' -> {EXPERIMENTS_PATH}")

        print(f"[OK] Saved confusion matrix : {cm_path}")
        print(f"[OK] Saved training curves  : {curves_path}")
        print(f"[OK] Saved metrics summary  : {METRICS_PATH}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained CNN on unseen test set.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="Path to .h5 model")
    parser.add_argument("--csv", type=str, default=TEST_SPLIT_PATH, help="Path to test split CSV")
    parser.add_argument("--tta", action="store_true", help="Enable 4-view Test-Time Augmentation")
    parser.add_argument("--tag", type=str, default=None, help="Experiment tag (e.g., E1_baseline, E2_adaptive)")
    args = parser.parse_args()
    evaluate_model(model_path=args.model, csv_path=args.csv, use_tta=args.tta, save_outputs=True, tag=args.tag)
