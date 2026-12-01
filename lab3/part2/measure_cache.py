"""
Part 2.4: measure the KV cache after context prefill and compression, before the question.

    CUDA_VISIBLE_DEVICES=0 python part2/measure_cache.py

Complete formula_bytes() below with the Part 1 formula. In the printed table, formula_MiB should equal
measured_MiB in every row.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MiB, cache_nbytes, free, load_pipeline, make_document, prefill, print_gpu
from my_presses import KeepFirstLastPress, MyKeyDiffPress


def formula_bytes(config, n_tokens):
    """KV cache bytes of this model for n_tokens tokens: Part 1 formula, GQA, batch size 1, float16."""
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    batch, bytes_per_element = 1, 2
    return 2 * config.num_hidden_layers * batch * n_tokens * config.num_key_value_heads * head_dim * bytes_per_element


def main():
    print_gpu()
    pipe = load_pipeline()
    doc = make_document()
    rows = []
    for name, press in [
        ("full cache", None),
        ("MyKeyDiffPress(0.5)", MyKeyDiffPress(0.5)),
        ("KeepFirstLastPress(4, 252)", KeepFirstLastPress(n_first=4, n_last=252)),
    ]:
        L, cache = prefill(pipe, doc, press)
        L_kept = cache.get_seq_length()
        rows.append(dict(press=name, L=L, L_kept=L_kept, formula_MiB=formula_bytes(pipe.model.config, L_kept) / MiB,
                         measured_MiB=cache_nbytes(cache) / MiB))
        del cache
        free()
    table = pd.DataFrame(rows)
    table["kept_fraction"] = table.L_kept / table.L
    table["saving"] = 1 - table.measured_MiB / table.measured_MiB[0]
    with pd.option_context("display.width", 200):
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
