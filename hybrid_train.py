"""
Phase 9: Train the hybrid model (needs a GPU; see DR_Hybrid_Colab.ipynb).

    python hybrid_train.py                                  # recommended: honest test score
    python hybrid_train.py --resnet_ckpt resnet50_dr_final.pth   # demo only, see below

Uses the SAME saved_model/{train,val,test}_split.csv as cnn_v2, so results compare fairly.

WARNING on --resnet_ckpt: the Colab ResNet was trained on its own random split, which contains
many images from OUR test set. Starting from it inflates the test score, so the checkpoint is
marked `leaky_init` and hybrid_evaluate.py flags its results. By default ResNet starts from
ImageNet weights and is trained only on our training split.
"""

import argparse
import contextlib
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score
from torch.utils.data import DataLoader

from hybrid_data import HybridDataset, load_views
from hybrid_model import NUM_CLASSES, HybridDRModel, save_checkpoint


def focal_loss(logits, labels, class_weights, gamma=2.0, smoothing=0.05):
    """Same Focal Loss + label smoothing + class weights as train.py, but on logits."""
    log_p = logits.float().log_softmax(dim=1)
    target = torch.nn.functional.one_hot(labels, NUM_CLASSES) * (1 - smoothing) + smoothing / NUM_CLASSES
    per_image = -(target * (1 - log_p.exp()) ** gamma * log_p).sum(dim=1)
    return (per_image * class_weights[labels]).mean()


def hybrid_loss(out, labels, class_weights, branch_weight=0.3, focus="hybrid"):
    """Main loss on the fused output + a small loss on each branch."""
    if focus != "hybrid":  # ablation: train one branch by itself
        return focal_loss(out[focus], labels, class_weights)
    # WHY branch losses? Without them the stronger ResNet takes over and the CNN stops learning.
    loss = focal_loss(out["hybrid"], labels, class_weights)
    for branch in ("cnn", "resnet"):
        loss = loss + branch_weight * focal_loss(out[branch], labels, class_weights)
    return loss


def run_epoch(model, loader, class_weights, device, optimizer=None, scaler=None, focus="hybrid",
              monitor=None):
    """One pass over the data. Trains if an optimizer is given. Returns (loss, accuracy, QWK, sensitivity)."""
    training = optimizer is not None
    # Mixed precision: float16 on GPU, bfloat16 on CPUs that support it (about 2x faster)
    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    amp = device == "cuda" or torch.backends.cpu.get_cpu_capability().startswith("AVX512")
    model.train(training)
    total_loss, preds, truth = 0.0, [], []
    for i, (cnn_x, res_x, y) in enumerate(loader):
        cnn_x = cnn_x.to(device, memory_format=torch.channels_last)
        res_x = res_x.to(device, memory_format=torch.channels_last)
        y = y.to(device)
        with monitor.batch(len(y)) if monitor and training else contextlib.nullcontext():
            with torch.set_grad_enabled(training):
                with torch.autocast(device, dtype=dtype, enabled=amp):
                    out = model(cnn_x, res_x)
                loss = hybrid_loss(out, y, class_weights, focus=focus)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                usable = True
                if monitor:
                    scaler.unscale_(optimizer)
                    usable = monitor.check_gradients([p for g in optimizer.param_groups for p in g["params"]])
                # GradScaler skips NaN steps itself on GPU; without it we must skip them here
                if usable or scaler.is_enabled():
                    scaler.step(optimizer)
                scaler.update()
        if training and monitor and i % 5 == 4:
            monitor.control(model, optimizer)
        total_loss += loss.item() * len(y)
        preds.append(out[focus].argmax(dim=1).cpu())
        truth.append(y.cpu())
    preds, truth = torch.cat(preds).numpy(), torch.cat(truth).numpy()
    qwk = cohen_kappa_score(truth, preds, weights="quadratic", labels=list(range(NUM_CLASSES)))
    sensitivity = [float((preds[truth == g] == g).mean()) if (truth == g).any() else 0.0 for g in range(NUM_CLASSES)]
    return total_loss / len(truth), float((preds == truth).mean()), float(np.nan_to_num(qwk)), sensitivity


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    splits = {}
    for name in ("train", "val"):
        df = pd.read_csv(os.path.join(args.split_dir, f"{name}_split.csv"))
        if args.limit:
            df = df.sample(n=min(args.limit, len(df)), random_state=args.seed)
        print(f"Loading {len(df)} {name} images...")
        splits[name] = load_views(df, args.img_dir, args.resnet_size)
    loaders = {
        name: DataLoader(
            HybridDataset(*data, augment=name == "train"),
            batch_size=args.batch_size,
            shuffle=name == "train",
            num_workers=args.workers,
            pin_memory=device == "cuda",
        )
        for name, data in splits.items()
    }

    # Square-root-smoothed class weights, same formula as train.py
    counts = np.bincount(splits["train"][2], minlength=NUM_CLASSES)
    weights = np.sqrt(counts.sum() / (NUM_CLASSES * np.maximum(counts, 1)))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    model = HybridDRModel(imagenet=args.resnet_init == "imagenet" and not (args.resnet_ckpt or args.imagenet_file))
    model.cnn.load_keras_h5(args.cnn_ckpt)
    if args.imagenet_file:
        model.resnet.load_imagenet_file(args.imagenet_file)
    if args.resnet_ckpt:
        model.resnet.load_colab_checkpoint(args.resnet_ckpt)
        print("[!] ResNet starts from a checkpoint trained on a different split: "
              "scores on our test set will be inflated.")
    model.to(device, memory_format=torch.channels_last)

    history, best_qwk = [], -np.inf
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    monitor = None
    if args.monitor:
        from hybrid_monitor import ControllerClient, TrainingMonitor

        token = os.environ.get("CONTROLLER_TOKEN")
        monitor = TrainingMonitor(
            args.focus, args.out, ControllerClient(args.controller_url, token) if token else None,
            allow_chaos=args.allow_chaos, endpoint=args.otlp_endpoint)
    for stage, epochs in ((1, args.stage1_epochs), (2, args.stage2_epochs)):
        # The CNN starts fully trained, so it has no fresh head: stage 1 would have nothing to learn
        heads, deep = model.set_stage(2 if args.focus == "cnn" else stage)
        optimizer = torch.optim.AdamW(
            [{"params": heads, "lr": 1e-3 if stage == 1 else 3e-4}]
            + ([{"params": deep, "lr": args.backbone_lr}] if deep else []),
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
        scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
        stale = 0
        if monitor:
            monitor.start_stage(optimizer)
        for epoch in range(1, epochs + 1):
            with monitor.span("epoch", stage=stage, epoch=epoch) if monitor else contextlib.nullcontext():
                with monitor.span("train") if monitor else contextlib.nullcontext():
                    tr = run_epoch(model, loaders["train"], class_weights, device, optimizer, scaler,
                                   args.focus, monitor)
                with monitor.span("validate") if monitor else contextlib.nullcontext():
                    va = run_epoch(model, loaders["val"], class_weights, device, focus=args.focus)
                if monitor:
                    monitor.end_epoch(stage, epoch, tr, va, max(best_qwk, va[2]), va[3])
            # Only one of them may steer the LR: the Grafana controller if it is reachable, else this
            if not (monitor and monitor.controller and monitor.controller.reachable):
                scheduler.step(va[0])
            history.append({"stage": stage, "epoch": epoch, "loss": tr[0], "accuracy": tr[1],
                            "val_loss": va[0], "val_accuracy": va[1], "val_qwk": va[2]})
            print(f"Stage {stage} epoch {epoch}/{epochs} | loss {tr[0]:.4f} | val loss {va[0]:.4f} "
                  f"| val acc {va[1]:.2%} | val QWK {va[2]:.4f}")
            # WHY select on validation QWK? It is the official APTOS metric. The test set is
            # never looked at here.
            if va[2] > best_qwk:
                best_qwk, stale = va[2], 0
                save_checkpoint(model, args.out, val_qwk=va[2], val_accuracy=va[1],
                                leaky_init=bool(args.resnet_ckpt), focus=args.focus, seed=args.seed,
                                resnet_size=args.resnet_size)
                if monitor:
                    monitor.log("best checkpoint saved", val_qwk=round(va[2], 4))
            else:
                stale += 1
                if stale >= args.patience:
                    print("Early stopping: validation QWK stopped improving.")
                    break

    if monitor:
        monitor.close()

    history_path = os.path.splitext(args.out)[0] + "_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n[OK] Best val QWK {best_qwk:.4f} -> {args.out}\n[OK] History -> {history_path}")
    return history


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the CNN + ResNet-50 hybrid.")
    p.add_argument("--img_dir", default=os.path.join("data", "train_images"))
    p.add_argument("--split_dir", default="saved_model")
    p.add_argument("--cnn_ckpt", default=os.path.join("saved_model", "versions", "cnn_v2.h5"))
    p.add_argument("--resnet_ckpt", help="Colab resnet50_dr_final.pth (inflates test score, see docstring)")
    p.add_argument("--imagenet_file", help="Local ImageNet ResNet-50 weights, instead of downloading them")
    p.add_argument("--focus", choices=["hybrid", "resnet", "cnn"], default="hybrid",
                   help="resnet/cnn: train that branch alone, for a fair ablation")
    p.add_argument("--resnet_size", type=int, default=224, help="ResNet input size; larger sees smaller lesions")
    p.add_argument("--resnet_init", choices=["imagenet", "random"], default="imagenet")
    p.add_argument("--out", default=os.path.join("saved_model", "hybrid.pt"))
    p.add_argument("--stage1_epochs", type=int, default=4)
    p.add_argument("--stage2_epochs", type=int, default=25)
    p.add_argument("--backbone_lr", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, help="Use only this many images per split (quick demos)")
    p.add_argument("--monitor", action="store_true", help="Send live telemetry (start it with `make up`)")
    p.add_argument("--otlp_endpoint", default="http://localhost:4318")
    p.add_argument("--controller_url", default="http://localhost:8008")
    p.add_argument("--allow_chaos", action="store_true", help="Demo only: accept injected faults")
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
