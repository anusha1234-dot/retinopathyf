"""Regenerate fixtures/cnn_v2_reference.json from the real Keras model (needs TensorFlow)."""

import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tensorflow.keras.models import load_model  # noqa: E402

from preprocess import preprocess_image  # noqa: E402

paths = sorted(glob.glob(os.path.join(ROOT, "samples", "*.png")))
model = load_model(os.path.join(ROOT, "saved_model", "versions", "cnn_v2.h5"), compile=False)
probs = model.predict(np.stack([preprocess_image(p) for p in paths]), verbose=0)
with open(os.path.join(ROOT, "tests", "fixtures", "cnn_v2_reference.json"), "w") as f:
    json.dump({os.path.basename(p): row.tolist() for p, row in zip(paths, probs)}, f, indent=2)
