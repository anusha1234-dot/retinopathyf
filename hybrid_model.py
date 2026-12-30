"""
Phase 9: Hybrid model = our custom CNN + the RetinaAI / Colab ResNet-50, joined by a learned gate.

    raw photo --+-- crop + CLAHE ---> Custom CNN (model.py) --> 128 features --+
                |                                                             +-> gate -> 5 grades
                +-- plain resize ---> ResNet-50 (RetinaAI) ---> 2048 features -+

WHY two different views? Each branch gets the preprocessing it was originally trained with, so
cnn_v2.h5 and a Colab `resnet50_dr_final.pth` both load without any mismatch. It also makes the
branches see different things: CLAHE brings out vessels/lesions, the raw view keeps true colour.

WHY PyTorch? The ResNet checkpoint is PyTorch and cannot be loaded by Keras, while our small CNN
is easy to copy across exactly (tests/test_hybrid.py proves the outputs match Keras).
"""

import h5py
import torch
from torch import nn
from torchvision import models

NUM_CLASSES = 5
FUSION_DIM = 256


class CustomCNN(nn.Module):
    """PyTorch copy of build_cnn_model() in model.py (same 423,397 parameters)."""

    def __init__(self):
        super().__init__()
        filters = [3, 32, 64, 128, 256]
        # WHY eps=1e-3? That is the Keras BatchNorm default (PyTorch uses 1e-5); without it the
        # copied weights would give slightly different answers.
        self.convs = nn.ModuleList(
            nn.Conv2d(filters[i], filters[i + 1], 3, padding=1, bias=False) for i in range(4)
        )
        self.bns = nn.ModuleList(nn.BatchNorm2d(f, eps=1e-3, momentum=0.01) for f in filters[1:])
        self.dense = nn.Linear(256, 128)
        self.dropout = nn.Dropout(0.5)
        self.out = nn.Linear(128, NUM_CLASSES)

    def forward(self, x):
        for conv, bn in zip(self.convs, self.bns):
            fmap = torch.relu(bn(conv(x)))  # after the loop: same tensor as Keras "relu_4"
            x = torch.max_pool2d(fmap, 2)
        features = torch.relu(self.dense(x.mean(dim=(2, 3))))
        return features, self.out(self.dropout(features)), fmap

    def load_keras_h5(self, path):
        """Copy weights from a Keras .h5 checkpoint (no TensorFlow needed)."""
        with h5py.File(path, "r") as f:
            root = f["model_weights"]

            def get(layer, name):
                # Keras 3 stores "beta"/"kernel"; Keras 2 stores "beta:0"/"kernel:0"
                group = root[layer][layer]
                return torch.from_numpy(group[name if name in group else f"{name}:0"][()])

            state = {}
            for i in range(4):
                # Keras kernels are (H, W, in, out); PyTorch wants (out, in, H, W)
                state[f"convs.{i}.weight"] = get(f"conv_{i + 1}", "kernel").permute(3, 2, 0, 1)
                bn = f"bn_{i + 1}"
                state[f"bns.{i}.weight"] = get(bn, "gamma")
                state[f"bns.{i}.bias"] = get(bn, "beta")
                state[f"bns.{i}.running_mean"] = get(bn, "moving_mean")
                state[f"bns.{i}.running_var"] = get(bn, "moving_variance")
                state[f"bns.{i}.num_batches_tracked"] = torch.tensor(0)
            for ours, keras_name in (("dense", "dense_128"), ("out", "output_probs")):
                state[f"{ours}.weight"] = get(keras_name, "kernel").T
                state[f"{ours}.bias"] = get(keras_name, "bias")
        self.load_state_dict(state, strict=True)


class ResNetBranch(nn.Module):
    """ResNet-50 with a 5-class head, laid out exactly like the Colab / RetinaAI checkpoint."""

    def __init__(self, imagenet=False):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if imagenet else None
        self.net = models.resnet50(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, NUM_CLASSES)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1((x - self.mean) / self.std))))
        fmap = n.layer4(n.layer3(n.layer2(n.layer1(x))))
        features = fmap.mean(dim=(2, 3))
        return features, n.fc(features), fmap

    def load_imagenet_file(self, path):
        """Load a local ImageNet ResNet-50 file (for machines that cannot reach pytorch.org)."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        # Drop the 1000-class ImageNet head and keep our own 5-class one
        state = {k: v for k, v in state.items() if not k.startswith("fc.")}
        state.update({f"fc.{k}": v for k, v in self.net.fc.state_dict().items()})
        self.net.load_state_dict(state, strict=True)

    def load_colab_checkpoint(self, path):
        """Load resnet50_dr_final.pth (or the bare best_resnet50_dr.pth state dict)."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.net.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)


class HybridDRModel(nn.Module):
    """Both networks plus gated fusion. Inputs are two [0, 1] batches shaped (N, 3, 224, 224)."""

    def __init__(self, imagenet=False):
        super().__init__()
        self.cnn = CustomCNN()
        self.resnet = ResNetBranch(imagenet=imagenet)
        # WHY project + LayerNorm? 2048 ResNet features would drown out 128 CNN features if we
        # simply concatenated them; this puts both on the same size and scale first.
        self.cnn_proj = nn.Sequential(nn.Linear(128, FUSION_DIM), nn.LayerNorm(FUSION_DIM))
        self.resnet_proj = nn.Sequential(nn.Linear(2048, FUSION_DIM), nn.LayerNorm(FUSION_DIM))
        # WHY a gate? It decides, per image and per feature, how much to trust each branch:
        # 1 = only ResNet, 0 = only custom CNN.
        self.gate = nn.Linear(FUSION_DIM * 2, FUSION_DIM)
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(0.4), nn.Linear(FUSION_DIM, NUM_CLASSES))

    def forward(self, cnn_view, resnet_view):
        cnn_feat, cnn_logits, cnn_map = self.cnn(cnn_view)
        res_feat, res_logits, res_map = self.resnet(resnet_view)
        c, r = self.cnn_proj(cnn_feat), self.resnet_proj(res_feat)
        g = torch.sigmoid(self.gate(torch.cat([r, c], dim=1)))
        return {
            "hybrid": self.head(g * r + (1 - g) * c),
            # Each branch keeps its own classifier, so one training run also tells us whether
            # the fusion really beats either network alone.
            "cnn": cnn_logits,
            "resnet": res_logits,
            "resnet_share": g.mean(dim=1),
            "cnn_map": cnn_map,
            "resnet_map": res_map,
        }

    def set_stage(self, stage):
        """Stage 1: train only the new fusion + ResNet head. Stage 2: also fine-tune deep layers."""
        for p in self.parameters():
            p.requires_grad = False
        heads = [self.cnn_proj, self.resnet_proj, self.gate, self.head, self.resnet.net.fc]
        deep = []
        if stage == 2:
            deep = [self.resnet.net.layer3, self.resnet.net.layer4, self.cnn.convs[3],
                    self.cnn.bns[3], self.cnn.dense, self.cnn.out]
        groups = [[p for m in ms for p in m.parameters()] for ms in (heads, deep)]
        for p in groups[0] + groups[1]:
            p.requires_grad = True
        return groups

    def train(self, mode=True):
        """Normal train mode, but BatchNorm keeps its pretrained statistics (small dataset)."""
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self


def save_checkpoint(model, path, **info):
    torch.save({"model_state_dict": model.state_dict(), **info}, path)


def load_checkpoint(path, device="cpu"):
    """Return (model ready for inference, info dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = HybridDRModel()
    model.load_state_dict(ckpt.pop("model_state_dict"), strict=True)
    return model.to(device).eval(), ckpt
