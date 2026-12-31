"""Phase 9: Image loading, augmentation and prediction helpers for the hybrid model."""

import os
import random
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from preprocess import IMG_SIZE, apply_clahe


def make_views(img_rgb, resnet_size=IMG_SIZE):
    """One RGB photo -> (custom-CNN view 224x224, ResNet view resnet_size x resnet_size), uint8."""
    # WHY a larger ResNet view? Microaneurysms, the first sign of DR, are a few pixels wide in the
    # original photo and vanish completely at 224x224.
    cnn_view = apply_clahe(img_rgb)  # crop + resize + CLAHE, exactly as in train.py
    # PIL bilinear is what torchvision's Resize used in the Colab notebook and RetinaAI backend
    resnet_view = np.array(Image.fromarray(img_rgb).resize((resnet_size, resnet_size), Image.BILINEAR))
    return cnn_view, resnet_view


def load_views(df, img_dir, resnet_size=IMG_SIZE):
    """Load every image in a split. Fails loudly if any are missing (silent skips skew metrics)."""
    if "image_path" in df:  # e.g. splits written by prepare_deepdrid.py
        paths = list(df["image_path"])
    else:
        paths = [os.path.join(img_dir, f"{code}.png") for code in df["id_code"]]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(paths)} images missing, e.g. {missing[0]}")

    def load(path):
        bgr = cv2.imread(path)
        if bgr is None:
            raise ValueError(f"Could not read image: {path}")
        return make_views(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), resnet_size)

    with ThreadPoolExecutor() as pool:
        views = list(pool.map(load, paths))
    return np.stack([v[0] for v in views]), np.stack([v[1] for v in views]), df["diagnosis"].to_numpy()


def _rotate(img, angle, scale=1.0):
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    return cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)


def augment_pair(views):
    """Same recipe as augment_image() in train.py, applied identically to both views."""
    # WHY Python's random, not numpy's? PyTorch re-seeds it in every DataLoader worker, so
    # workers never repeat each other's augmentations.
    flip_h, flip_v = random.random() < 0.5, random.random() < 0.5
    angle, scale = random.uniform(-20, 20), random.uniform(0.9, 1.1)
    contrast, brightness = random.uniform(0.85, 1.15), random.uniform(-12, 12)
    out = []
    for img in views:
        if flip_h:
            img = cv2.flip(img, 1)
        if flip_v:
            img = cv2.flip(img, 0)
        img = _rotate(img, angle, scale).astype(np.float32) * contrast + brightness
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    return out


def to_tensor(img):
    """uint8 HWC -> float32 CHW in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0


class HybridDataset(Dataset):
    def __init__(self, cnn_views, resnet_views, labels, augment=False):
        self.cnn_views, self.resnet_views, self.labels = cnn_views, resnet_views, labels
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        views = (self.cnn_views[i], self.resnet_views[i])
        if self.augment:
            views = augment_pair(views)
        return to_tensor(views[0]), to_tensor(views[1]), int(self.labels[i])


def tta_views(view):
    """The same 4 views as evaluate.py: original, mirror, +10 and -10 degrees."""
    return [view, view[:, ::-1], _rotate(view, 10), _rotate(view, -10)]


@torch.inference_mode()
def predict_views(model, cnn_views, resnet_views, use_tta=False, batch_size=32):
    """Return softmax probabilities for the hybrid and each branch, plus the ResNet gate share."""
    device = next(model.parameters()).device
    n_views = 4 if use_tta else 1
    keys = ("hybrid", "cnn", "resnet", "resnet_share")
    collected = {k: [] for k in keys}
    for start in range(0, len(cnn_views), batch_size):
        chunk = slice(start, start + batch_size)
        batches = []
        for views in (cnn_views[chunk], resnet_views[chunk]):
            expanded = [t for v in views for t in (tta_views(v) if use_tta else [v])]
            batches.append(torch.stack([to_tensor(t) for t in expanded]).to(device))
        out = model(*batches)
        for k in keys:
            values = out[k] if k == "resnet_share" else out[k].softmax(dim=1)
            # Average the TTA copies of each image
            collected[k].append(values.reshape(-1, n_views, *values.shape[1:]).mean(dim=1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in collected.items()}


def gradcam(model, cnn_view, resnet_view, grade=None):
    """Grad-CAM of the *fused* prediction (or a given grade) in each branch -> (cnn heatmap, resnet heatmap) in [0, 1]."""
    device = next(model.parameters()).device
    with torch.enable_grad():
        # Inputs require grad so this works even when the model weights are frozen
        inputs = [to_tensor(v)[None].to(device).requires_grad_() for v in (cnn_view, resnet_view)]
        out = model(*inputs)
        maps = [out["cnn_map"], out["resnet_map"]]
        logits = out["hybrid"][0]
        grads = torch.autograd.grad(logits.max() if grade is None else logits[grade], maps)
    heatmaps = []
    for fmap, grad in zip(maps, grads):
        cam = torch.relu((fmap * grad.mean(dim=(2, 3), keepdim=True)).sum(dim=1))[0]
        heatmaps.append((cam / (cam.max() + 1e-8)).detach().cpu().numpy())
    return heatmaps
