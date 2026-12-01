"""
Part 2.1: see how a press plugs into the model.

    CUDA_VISIBLE_DEVICES=0 python part2/inspect_press.py

Wraps KnormPress to print what attention layer 0 sees during the prefill: the hook, the call order,
the tensor shapes, and the cache length before and after compression.
"""

import sys
from pathlib import Path

import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import context_ids_of, load_pipeline, make_document, print_gpu
from kvpress import KnormPress


class ShapeReportingKnormPress(KnormPress):
    """KnormPress with logging: both overrides only print, then delegate to the parent class with super()."""

    def score(self, module, hidden_states, keys, values, attentions, kwargs):
        scores = super().score(module, hidden_states, keys, values, attentions, kwargs)
        if module.layer_idx == 0:
            print(f"  score() on attention layer {module.layer_idx}")
            print(f"  hidden_states: {tuple(hidden_states.shape)}   [batch, L, hidden_size]")
            print(f"  keys:          {tuple(keys.shape)}   [batch, kv_heads, L, head_dim]")
            print(f"  values:        {tuple(values.shape)}")
            print(f"  attentions:    {None if attentions is None else tuple(attentions.shape)}")
            print(f"  scores:        {tuple(scores.shape)}        [batch, kv_heads, L]")
        return scores

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        if module.layer_idx == 0:
            print("enter compress(): delegate to ScorerPress.compress()")
        keys, values = super().compress(module, hidden_states, keys, values, attentions, kwargs)
        if module.layer_idx == 0:
            print(f"return from compress: {tuple(keys.shape)}   [batch, kv_heads, L_kept, head_dim]")
        return keys, values


def main():
    print_gpu()
    pipe = load_pipeline()
    model = pipe.model
    context_ids = context_ids_of(pipe, make_document())
    press = ShapeReportingKnormPress(compression_ratio=0.5)
    attention_0 = model.model.layers[0].self_attn
    cache = DynamicCache()
    with torch.no_grad(), press(model):
        print("hooks on layer 0 inside `with`:", len(attention_0._forward_hooks))
        model.model(input_ids=context_ids, past_key_values=cache)
    print("hooks on layer 0 after `with`: ", len(attention_0._forward_hooks))
    print("context tokens:", context_ids.shape[1], "| tokens in the cache:", cache.get_seq_length())


if __name__ == "__main__":
    main()
