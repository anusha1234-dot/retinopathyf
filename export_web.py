"""
Phase 11: Export one hybrid for the browser demo page: ONNX with compressed weights (under 32 MB).

    python export_web.py --model saved_model/hybrid_3.pt --out web_model/model.bin

Large layers are stored as int8 and small, more sensitive ones as float16. All calculations stay in
float32, so results barely change.
"""

import argparse
import os

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

from hybrid_model import load_checkpoint


class Probabilities(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, cnn, resnet):
        out = self.model(cnn, resnet)
        return out["hybrid"].softmax(1), out["cnn"].softmax(1), out["resnet"].softmax(1)


def compress_weights(model, int8_from=300_000):
    """Store big weights as per-channel int8 and the rest as float16; decode them when loading."""
    graph, nodes, tensors = model.graph, [], []
    for init in graph.initializer:
        w = numpy_helper.to_array(init)
        n = init.name
        if w.dtype != np.float32 or w.size < 2000:
            tensors.append(init)
            continue
        if w.size < int8_from or w.ndim < 2:
            tensors.append(numpy_helper.from_array(w.astype(np.float16), n + "_h"))
            nodes.append(helper.make_node("Cast", [n + "_h"], [n], to=onnx.TensorProto.FLOAT))
            continue
        scale = np.maximum(np.abs(w).reshape(len(w), -1).max(axis=1), 1e-8) / 127
        q = np.clip(np.round(w / scale.reshape(-1, *[1] * (w.ndim - 1))), -127, 127).astype(np.int8)
        tensors += [numpy_helper.from_array(q, n + "_q"), numpy_helper.from_array(scale.astype(np.float32), n + "_s"),
                    numpy_helper.from_array(np.zeros(len(w), np.int8), n + "_z")]
        nodes.append(helper.make_node("DequantizeLinear", [n + "_q", n + "_s", n + "_z"], [n], axis=0))
    everything = nodes + list(graph.node)
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(tensors)
    graph.node.extend(everything)
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.join("saved_model", "hybrid_448.pt"))
    p.add_argument("--out", default=os.path.join("web_model", "model.bin"))
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    model, info = load_checkpoint(a.model)
    size = info.get("resnet_size", 224)  # also goes into card.json as "resnet_size"
    torch.onnx.export(Probabilities(model).eval(), (torch.rand(2, 3, 224, 224), torch.rand(2, 3, size, size)), a.out + ".onnx", dynamo=False,
                      input_names=["cnn_view", "resnet_view"], output_names=["hybrid", "cnn", "resnet"], opset_version=17,
                      dynamic_axes={k: {0: "batch"} for k in ("cnn_view", "resnet_view", "hybrid", "cnn", "resnet")})
    onnx.save(compress_weights(onnx.load(a.out + ".onnx")), a.out)
    os.remove(a.out + ".onnx")
    print(f"{a.out}: {os.path.getsize(a.out) / 1e6:.1f} MB")
