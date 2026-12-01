"""
Part 2.3.1: a complete example press, MyKnormPress (not graded).

    CUDA_VISIBLE_DEVICES=0 python part2/knorm_example.py

Knorm keeps the keys with the smallest L2 norms, so score() returns the negative norm.
The top-k selection and the gathering of keys and values are inherited from ScorerPress.compress().
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ask, load_pipeline, make_document, print_gpu
from kvpress import KnormPress, ScorerPress


@dataclass
class MyKnormPress(ScorerPress):
    compression_ratio: float = 0.0

    def score(self, module, hidden_states, keys, values, attentions, kwargs):
        # keys: (batch, num_kv_heads, seq_len, head_dim) -> scores: (batch, num_kv_heads, seq_len)
        # float32 avoids ties caused by float16 rounding
        return -keys.float().norm(dim=-1)


def main():
    # A toy example: 1 batch, 1 head, 6 tokens, head_dim 2
    toy_keys = torch.tensor([[[[3.0, 0.0], [0.0, 1.0], [2.0, 2.0], [0.0, 0.5], [4.0, 3.0], [1.0, 0.0]]]])
    toy_module = SimpleNamespace(head_dim=2, layer_idx=0)  # ScorerPress.compress only needs module.head_dim
    toy_press = MyKnormPress(compression_ratio=0.5)
    print("norms:    ", toy_keys.norm(dim=-1)[0, 0].tolist())
    print("scores:   ", toy_press.score(toy_module, None, toy_keys, toy_keys, None, {})[0, 0].tolist())
    kept_keys, _ = toy_press.compress(toy_module, None, toy_keys, toy_keys.clone(), None, {})
    print("kept keys:", kept_keys[0, 0].tolist(), "\n")

    print_gpu()
    pipe = load_pipeline()
    doc = make_document()
    print("MyKnormPress(0.5):", ask(pipe, doc, MyKnormPress(0.5)))
    print("KnormPress(0.5):  ", ask(pipe, doc, KnormPress(0.5)))


if __name__ == "__main__":
    main()
