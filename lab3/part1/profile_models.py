"""
Part 1.3: load four models, print the config fields that set the KV cache size, and measure the cache.

    CUDA_VISIBLE_DEVICES=0 python part1/profile_models.py

For each model, prints its config and the cache after a 1024-token prefill, then saves the measured cache size
for 1024-8192 tokens to part1/kv_cache_size.png.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DEVICE, DTYPE, MiB, cache_nbytes, free, print_gpu

PROFILE_MODELS = [
    "meta-llama/Llama-3.2-3B-Instruct",
    "google/gemma-2b",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
]
SEQ_LENS = [1024, 2048, 4096, 8192]
# Prefill in chunks of this many tokens: on a T4, attention over 8192 tokens at once does not fit in memory.
# The cache ends up exactly the same as with one long prefill.
CHUNK = 1024


def head_dim_of(cfg):
    return getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads


def main():
    print_gpu()
    measured = {}
    for name in PROFILE_MODELS:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=DTYPE, device_map=DEVICE).eval()
        cfg = model.config
        measured[name] = {}
        for seq_len in SEQ_LENS:
            ids = torch.randint(0, cfg.vocab_size, (1, seq_len), device=DEVICE)
            cache = DynamicCache()
            with torch.no_grad():
                for start in range(0, seq_len, CHUNK):
                    model.model(input_ids=ids[:, start:start + CHUNK], past_key_values=cache)
            measured[name][seq_len] = cache_nbytes(cache)
            if seq_len == SEQ_LENS[0]:
                print(name)
                print(f"  config: num_hidden_layers={cfg.num_hidden_layers}, "
                      f"num_attention_heads={cfg.num_attention_heads}, "
                      f"num_key_value_heads={cfg.num_key_value_heads}, head_dim={head_dim_of(cfg)}")
                print(f"  cache after a {seq_len}-token prefill: {len(cache.layers)} layers, "
                      f"keys {tuple(cache.layers[0].keys.shape)}, values {tuple(cache.layers[0].values.shape)}, "
                      f"dtype {cache.layers[0].keys.dtype}")
                print(f"  measured KV cache size: {measured[name][seq_len] / MiB:.1f} MiB")
            del cache, ids
        del model
        free()

    plt.figure(figsize=(6, 4))
    for name in PROFILE_MODELS:
        plt.plot(SEQ_LENS, [measured[name][n] / MiB for n in SEQ_LENS], "o-", label=name.split("/")[-1])
    plt.xlabel("sequence length (tokens)")
    plt.ylabel("KV cache (MiB)")
    plt.title("Measured KV cache size (float16, batch=1)")
    plt.legend()
    out = Path(__file__).resolve().parent / "kv_cache_size.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
