"""
Phase 11: Tune the app's safety limits on VALIDATION photos, then measure it once on TEST photos.

    python make_model_card.py --split_dir data/deepdrid_splits

Writes saved_model/model_card.json. The doctor's report quotes its numbers, so run this again
whenever the saved_model/hybrid*.pt files change.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from eye_model import EyeModel, calibrate
from hybrid_data import load_views, predict_views
from patient_report import assess


def ensemble_probs(model, csv_path, img_dir):
    df, member_probs, loaded = pd.read_csv(csv_path), [], None
    for path, member, size in zip(model.paths, model.models, model.sizes):
        if loaded != size:
            cnn, resnet, y = load_views(df, img_dir, size)
            loaded = size
        member_probs.append(predict_views(member, cnn, resnet, use_tta=True, batch_size=8)["hybrid"])
        print(f"  {os.path.basename(path)}: accuracy {(member_probs[-1].argmax(axis=1) == y).mean():.1%}")
    return np.mean(member_probs, axis=0).astype(float), y


def tune(probs, y, target_sensitivity=0.90):
    """Pick calibration and limits. Only ever call this with validation data."""
    def loss(t):
        return -np.log(np.clip(calibrate(probs, t)[np.arange(len(y)), y], 1e-9, 1)).mean()

    temperature = min(np.arange(0.3, 3.01, 0.05), key=loss)
    p = calibrate(probs, temperature)
    referable = p[:, 2:].sum(axis=1)
    # Highest limit that still sends the target share of stage 2+ photos to a doctor
    refer = max((t for t in np.arange(0.05, 0.51, 0.01) if (referable[y >= 2] >= t).mean() >= target_sensitivity),
                default=0.05)
    # "Unsure" = confidence band in which the exact stage is wrong at least as often as right
    confidence, right = p.max(axis=1), p.argmax(axis=1) == y
    unsure = 0.35
    for t in np.arange(0.35, 0.71, 0.05):
        band = (confidence >= t - 0.05) & (confidence < t + 0.05)
        if band.sum() >= 15 and right[band].mean() <= 0.5:
            unsure = t
    return {"temperature": round(float(temperature), 2), "refer_probability": round(float(refer), 2),
            "min_confidence": round(float(unsure), 2)}


def measure(probs, y, settings):
    p = calibrate(probs, settings["temperature"])
    outcomes = [assess(row, settings) for row in p]
    pred = np.array([o.grade for o in outcomes])
    refer = np.array([o.grade >= 2 or o.unclear for o in outcomes])
    all_clear = np.array([o.grade == 0 and not o.unclear for o in outcomes])
    count = lambda hits, total: [int(hits.sum()), int(total)]  # noqa: E731
    return {
        "n": len(y),
        "correct": count(pred == y, len(y)),
        "within_one_grade": count(abs(pred - y) <= 1, len(y)),
        "qwk": round(float(cohen_kappa_score(y, pred, weights="quadratic")), 4),
        "refer_sensitivity": count(refer & (y >= 2), (y >= 2).sum()),
        "refer_specificity": count(~refer & (y < 2), (y < 2).sum()),
        "referable_told_no_signs": count(all_clear & (y >= 2), (y >= 2).sum()),
        "per_grade": [{"sensitivity": count((pred == g) & (y == g), (y == g).sum()),
                       "specificity": count((pred != g) & (y != g), (y != g).sum()),
                       "ppv": count((pred == g) & (y == g), (pred == g).sum())} for g in range(5)],
    }


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split_dir", default=os.path.join("data", "deepdrid_splits"))
    a.add_argument("--img_dir", default=os.path.join("data", "train_images"))
    a.add_argument("--model_dir", default="saved_model")
    a.add_argument("--dataset", default="DeepDRiD, official evaluation set")
    args = a.parse_args()
    model = EyeModel(args.model_dir)
    print("Validation photos:")
    probs, y = ensemble_probs(model, os.path.join(args.split_dir, "val_split.csv"), args.img_dir)
    settings = tune(probs, y)
    validation = measure(probs, y, settings)
    print("Settings:", settings, "\nTest photos:")
    probs, y = ensemble_probs(model, os.path.join(args.split_dir, "test_split.csv"), args.img_dir)
    test = measure(probs, y, settings)
    card = {"members": [os.path.basename(p) for p in model.paths], "dataset": args.dataset,
            "settings": settings, "validation": validation, "test": test}
    with open(os.path.join(args.model_dir, "model_card.json"), "w") as f:
        json.dump(card, f, indent=2)
    print(json.dumps(test, indent=1))
