"""
Public tests for formula_bytes() in part2/measure_cache.py (Part 2.4). From the lab root:

    python -m pytest part2/tests -q -k formula_bytes
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from measure_cache import formula_bytes

# the fields of Llama-3.2-3B-Instruct's config that matter for the KV cache
LLAMA_3B = SimpleNamespace(num_hidden_layers=28, num_attention_heads=24, num_key_value_heads=8, head_dim=128)


@pytest.mark.parametrize("n_tokens,expected", [(1483, 170_082_304), (741, 84_983_808), (256, 29_360_128)])
def test_formula_bytes_llama_3b(n_tokens, expected):
    assert formula_bytes(LLAMA_3B, n_tokens) == expected


def test_formula_bytes_counts_key_value_heads():
    config = SimpleNamespace(num_hidden_layers=10, num_attention_heads=8, num_key_value_heads=2, head_dim=64)
    assert formula_bytes(config, 100) == 512_000
