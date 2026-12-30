"""
Tests for the hybrid model. Run with:  python -m pytest tests -q

They need no GPU, no internet, no TensorFlow and no APTOS download: the five photos in samples/
stand in for a dataset. They check that the code is correct, NOT that the model is accurate.
"""

import glob
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import hybrid_compare  # noqa: E402
import hybrid_data  # noqa: E402
import hybrid_evaluate  # noqa: E402
import hybrid_train  # noqa: E402
from hybrid_model import CustomCNN, HybridDRModel, ResNetBranch, load_checkpoint, save_checkpoint  # noqa: E402

CNN_CKPT = os.path.join(ROOT, "saved_model", "versions", "cnn_v2.h5")
SAMPLES = sorted(glob.glob(os.path.join(ROOT, "samples", "*.png")))


@pytest.fixture(scope="session")
def views():
    pairs = [hybrid_data.make_views(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)) for p in SAMPLES]
    return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])


@pytest.fixture(scope="session")
def model():
    torch.manual_seed(0)
    m = HybridDRModel()
    m.cnn.load_keras_h5(CNN_CKPT)
    return m.eval()


def batch(images):
    return torch.stack([hybrid_data.to_tensor(i) for i in images])


# ---------- the two source models are reproduced faithfully ----------

def test_cnn_has_same_parameter_count_as_model_py():
    # Keras counts BatchNorm's moving averages too (2 per filter)
    cnn = CustomCNN()
    trainable = sum(p.numel() for p in cnn.parameters())
    assert trainable + 2 * (32 + 64 + 128 + 256) == 423_397


def test_ported_cnn_matches_real_keras_predictions(views):
    with open(os.path.join(ROOT, "tests", "fixtures", "cnn_v2_reference.json")) as f:
        reference = json.load(f)
    cnn = CustomCNN()
    cnn.load_keras_h5(CNN_CKPT)
    with torch.no_grad():
        probs = cnn.eval()(batch(views[0]))[1].softmax(dim=1).numpy()
    expected = np.array([reference[os.path.basename(p)] for p in SAMPLES])
    np.testing.assert_allclose(probs, expected, atol=1e-4)


def test_colab_checkpoint_loads_and_gives_same_output(tmp_path, views):
    """Build a file in the notebook's exact format and compare with the notebook's own inference."""
    original = models.resnet50(weights=None)
    original.fc = torch.nn.Linear(2048, 5)
    original.eval()
    path = tmp_path / "resnet50_dr_final.pth"
    torch.save({"model_state_dict": original.state_dict(), "input_size": 224}, path)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    branch = ResNetBranch()
    branch.load_colab_checkpoint(path)
    branch.eval()
    with torch.no_grad():
        expected = original(transform(Image.open(SAMPLES[0]).convert("RGB"))[None])
        actual = branch(batch(views[1][:1]))[1]
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_imagenet_file_replaces_backbone_but_keeps_five_class_head(tmp_path):
    source = models.resnet50(weights=None)  # 1000-class head, like ImageNet weights
    torch.save(source.state_dict(), tmp_path / "imagenet.pth")
    branch = ResNetBranch()
    head = branch.net.fc.weight.clone()
    branch.load_imagenet_file(tmp_path / "imagenet.pth")
    assert torch.equal(branch.net.conv1.weight, source.conv1.weight)
    assert torch.equal(branch.net.fc.weight, head)


# ---------- fusion behaviour ----------

def test_both_branches_influence_the_fused_output(model, views):
    a, b = batch(views[0][:1]), batch(views[1][:1])
    with torch.no_grad():
        base = model(a, b)
        no_cnn = model(torch.zeros_like(a), b)["hybrid"]
        no_resnet = model(a, torch.zeros_like(b))["hybrid"]
    assert base["hybrid"].shape == (1, 5)
    assert 0 < base["resnet_share"].item() < 1
    assert not torch.allclose(base["hybrid"], no_cnn, atol=1e-4)
    assert not torch.allclose(base["hybrid"], no_resnet, atol=1e-4)


def test_stages_train_only_the_intended_layers_and_freeze_batchnorm(views):
    m = HybridDRModel()
    x = batch(views[0][:2]), batch(views[1][:2])
    y = torch.tensor([0, 4])
    for stage in (1, 2):
        groups = m.set_stage(stage)
        m.train()
        before = {k: v.clone() for k, v in m.state_dict().items()}
        opt = torch.optim.SGD([p for g in groups for p in g], lr=0.1)
        hybrid_train.hybrid_loss(m(*x), y, torch.ones(5)).backward()
        opt.step()
        changed = {k for k, v in m.state_dict().items() if not torch.equal(v, before[k])}
        opt.zero_grad()
        assert "head.2.weight" in changed and "resnet.net.fc.weight" in changed
        assert not any(k.startswith(("resnet.net.conv1", "resnet.net.layer1", "cnn.convs.0")) for k in changed)
        assert not any("running_" in k for k in changed)
        deep_moved = any(k.startswith("resnet.net.layer4") for k in changed)
        assert deep_moved == (stage == 2)
        assert ("cnn.convs.3.weight" in changed) == (stage == 2)


def test_focal_loss_matches_train_py_formula():
    logits = torch.tensor([[2.0, 0.5, -1.0, 0.0, 0.3], [0.1, 0.2, 0.3, 0.4, 0.5]])
    labels = torch.tensor([0, 3])
    weights = torch.tensor([0.5, 1.0, 1.0, 2.0, 1.0])
    p = np.exp(logits.numpy()) / np.exp(logits.numpy()).sum(axis=1, keepdims=True)
    y = np.eye(5)[labels] * 0.95 + 0.01
    expected = ((1 - p) ** 2 * -y * np.log(p)).sum(axis=1) @ np.array([0.5, 2.0]) / 2
    assert hybrid_train.focal_loss(logits, labels, weights).item() == pytest.approx(expected, rel=1e-5)


def test_hybrid_and_resnet_head_learn_on_a_tiny_batch(views):
    """Overfitting five photos is the standard check that gradients reach every trainable part."""
    torch.manual_seed(42)
    m = HybridDRModel()
    m.cnn.load_keras_h5(CNN_CKPT)
    x, y = (batch(views[0]), batch(views[1])), torch.arange(5)
    # Pretrained ResNets come with real BatchNorm statistics; give the random one some too,
    # otherwise its features are ~25x too large and the head cannot train.
    bns = [b for b in m.resnet.modules() if isinstance(b, torch.nn.BatchNorm2d)]
    for bn in bns:
        bn.momentum = None
        bn.train()
    with torch.no_grad():
        m.resnet(x[1])

    def losses():
        m.eval()
        with torch.no_grad():
            out = m(*x)
        return [hybrid_train.focal_loss(out[k], y, torch.ones(5)).item() for k in ("hybrid", "resnet")]

    heads, _ = m.set_stage(1)
    opt = torch.optim.AdamW(heads, lr=1e-3)
    start = losses()
    for _ in range(12):
        m.train()
        loss = hybrid_train.hybrid_loss(m(*x), y, torch.ones(5))
        opt.zero_grad()
        loss.backward()
        opt.step()
    end = losses()
    assert end[0] < start[0] / 2 and end[1] < start[1] / 1.5


# ---------- data ----------

def test_augmentation_moves_both_views_together(views):
    img = views[1][0]
    a, b = hybrid_data.augment_pair((img, img))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, img)


def test_missing_images_raise_instead_of_being_skipped(tmp_path):
    with pytest.raises(FileNotFoundError, match="1 of 1"):
        hybrid_data.load_views(pd.DataFrame({"id_code": ["nope"], "diagnosis": [0]}), str(tmp_path))


def test_committed_splits_do_not_overlap():
    ids = [set(pd.read_csv(os.path.join(ROOT, "saved_model", f"{n}_split.csv"))["id_code"])
           for n in ("train", "val", "test")]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_image_path_column_is_used_when_present():
    df = pd.DataFrame({"id_code": ["x"], "diagnosis": [3], "image_path": [SAMPLES[3]]})
    cnn, resnet, y = hybrid_data.load_views(df, "unused")
    assert cnn.shape == resnet.shape == (1, 224, 224, 3) and y.tolist() == [3]


# ---------- prediction ----------

def test_tta_is_the_mean_of_four_views(model, views):
    cnn, res = views[0][:2], views[1][:2]
    tta = hybrid_data.predict_views(model, cnn, res, use_tta=True)
    for i in range(2):
        singles = hybrid_data.predict_views(
            model, np.stack(hybrid_data.tta_views(cnn[i])), np.stack(hybrid_data.tta_views(res[i])))
        np.testing.assert_allclose(tta["hybrid"][i], singles["hybrid"].mean(axis=0), atol=1e-5)
    np.testing.assert_allclose(tta["hybrid"].sum(axis=1), 1, atol=1e-5)


def test_gradcam_shapes_and_range(model, views):
    cnn_map, resnet_map = hybrid_data.gradcam(model, views[0][2], views[1][2])
    assert cnn_map.shape == (28, 28) and resnet_map.shape == (7, 7)
    for heatmap in (cnn_map, resnet_map):
        assert np.isfinite(heatmap).all() and heatmap.min() >= 0 and heatmap.max() <= 1


def test_checkpoint_round_trip(model, views, tmp_path):
    path = tmp_path / "hybrid.pt"
    save_checkpoint(model, path, val_qwk=0.5, leaky_init=False)
    loaded, info = load_checkpoint(path)
    assert info == {"val_qwk": 0.5, "leaky_init": False}
    before = hybrid_data.predict_views(model, views[0], views[1])
    after = hybrid_data.predict_views(loaded, views[0], views[1])
    np.testing.assert_allclose(before["hybrid"], after["hybrid"], atol=1e-6)


def test_bootstrap_detects_a_real_gap_and_not_a_fake_one():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 400)
    patients = np.repeat(np.arange(100), 4)
    noisy = np.where(rng.random(400) < 0.5, rng.integers(0, 5, 400), y)
    assert hybrid_compare.bootstrap_difference(y, y, noisy, patients, n=200)["significant"]
    same = hybrid_compare.bootstrap_difference(y, noisy, noisy, patients, n=200)
    assert same["difference"] == 0 and not same["significant"]


# ---------- whole pipeline ----------

def test_single_branch_ablation_ignores_the_other_outputs():
    y, w = torch.tensor([1]), torch.ones(5)
    out = {k: torch.randn(1, 5, requires_grad=True) for k in ("hybrid", "cnn", "resnet")}
    hybrid_train.hybrid_loss(out, y, w, focus="resnet").backward()
    assert out["resnet"].grad is not None and out["hybrid"].grad is None and out["cnn"].grad is None


@pytest.mark.parametrize("focus", ["cnn", "resnet"])
def test_every_stage_can_train_a_single_branch(focus, views):
    x, y = (batch(views[0][:2]), batch(views[1][:2])), torch.tensor([0, 4])
    m = HybridDRModel()
    for stage in (1, 2):
        m.set_stage(2 if focus == "cnn" else stage)
        hybrid_train.hybrid_loss(m(*x), y, torch.ones(5), focus=focus).backward()


@pytest.mark.parametrize("leaky", [False, True])
def test_train_then_evaluate_end_to_end(tmp_path, leaky):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for grade, path in enumerate(SAMPLES):
        cv2.imwrite(str(img_dir / f"g{grade}.png"), cv2.resize(cv2.imread(path), (300, 300)))
    df = pd.DataFrame({"id_code": [f"g{i}" for i in range(5)], "diagnosis": range(5)})
    for name in ("train", "val", "test"):
        df.to_csv(tmp_path / f"{name}_split.csv", index=False)

    argv = ["--img_dir", str(img_dir), "--split_dir", str(tmp_path), "--cnn_ckpt", CNN_CKPT,
            "--resnet_init", "random", "--out", str(tmp_path / "hybrid.pt"), "--workers", "0",
            "--stage1_epochs", "4", "--stage2_epochs", "1", "--batch_size", "5"]
    if leaky:
        torch.save({"model_state_dict": ResNetBranch().net.state_dict()}, tmp_path / "resnet.pth")
        argv += ["--resnet_ckpt", str(tmp_path / "resnet.pth")]
    history = hybrid_train.train(hybrid_train.parse_args(argv))
    assert [h["stage"] for h in history] == [1, 1, 1, 1, 2]
    assert all(np.isfinite(h["loss"]) for h in history)

    results = hybrid_evaluate.evaluate_hybrid(
        str(tmp_path / "hybrid.pt"), str(tmp_path / "test_split.csv"), str(img_dir), str(tmp_path), tag="T")
    assert set(results) == {"hybrid", "resnet_only", "cnn_only"}
    logged = json.loads((tmp_path / "experiments.json").read_text())
    # A score from a leaky checkpoint must never be logged under a clean name
    assert ("T_hybrid_LEAKY" in logged) == leaky and ("T_hybrid" in logged) == (not leaky)
