"""
Phase 11: The model behind the user app: several trained hybrids voting together.

WHY an ensemble? Each training run makes different mistakes. Averaging them is steadier than any
single one. Every saved_model/hybrid*.pt is used, so one file works too, just less accurately.
"""

import glob
import json
import os
import threading

import cv2
import numpy as np

from hybrid_data import gradcam, make_views, predict_views
from hybrid_model import load_checkpoint

DEFAULTS = {"temperature": 1.0, "min_confidence": 0.45, "refer_probability": 0.30}


def calibrate(probs, temperature):
    """Rescale confidence so that '70% sure' is right about 70% of the time. Keeps the ranking."""
    scaled = np.clip(probs, 1e-7, 1.0) ** (1.0 / temperature)
    return scaled / scaled.sum(axis=-1, keepdims=True)


class EyeModel:
    def __init__(self, folder="saved_model"):
        self.paths = sorted(glob.glob(os.path.join(folder, "hybrid*.pt")))
        loaded = [load_checkpoint(p) for p in self.paths]
        self.models = [m for m, _ in loaded]
        self.sizes = [info.get("resnet_size", 224) for _, info in loaded]  # ResNet input size of each
        self._lock = threading.Lock()  # one photo at a time: parallel ones would only slow each other
        self.card = None
        card_path = os.path.join(folder, "model_card.json")
        if os.path.exists(card_path):
            with open(card_path) as f:
                card = json.load(f)
            # Measured results are only true for exactly the files they were measured on
            if card["members"] == [os.path.basename(p) for p in self.paths]:
                self.card = card
            else:
                print("[!] model_card.json describes other model files; run make_model_card.py again")
        self.settings = {**DEFAULTS, **(self.card or {}).get("settings", {})}

    @property
    def ready(self):
        return bool(self.models)

    def predict(self, img_rgb):
        """Return calibrated probabilities plus what each network and each member said."""
        views = {size: make_views(img_rgb, size) for size in set(self.sizes)}
        with self._lock:
            outs = [predict_views(m, views[z][0][None], views[z][1][None], use_tta=True)
                    for m, z in zip(self.models, self.sizes)]
        t = self.settings["temperature"]
        return {
            "probs": calibrate(np.mean([o["hybrid"][0] for o in outs], axis=0), t),
            "members": [int(o["hybrid"][0].argmax()) for o in outs],
            "cnn": int(np.mean([o["cnn"][0] for o in outs], axis=0).argmax()),
            "resnet": int(np.mean([o["resnet"][0] for o in outs], axis=0).argmax()),
        }

    def explain(self, img_rgb, grade):
        """Average Grad-CAM for one grade -> (cnn heatmap, resnet heatmap)."""
        with self._lock:
            maps = [gradcam(m, *make_views(img_rgb, z), grade) for m, z in zip(self.models, self.sizes)]
        # Models with different input sizes give heatmaps of different sizes: scale before averaging
        return tuple(np.mean([cv2.resize(m[i], (56, 56)) for m in maps], axis=0) for i in (0, 1))
