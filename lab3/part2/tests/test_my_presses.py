"""
Public tests for lab/part2/my_presses.py.

    cd lab/part2 && python -m pytest tests -q
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from kvpress import SnapKVPress
from kvpress.utils import compute_n_kept
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaRotaryEmbedding, apply_rotary_pos_emb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from my_presses import KeepFirstLastPress, MyKeyDiffPress, MyPyramidKVPress, MySnapKVPress

torch.set_grad_enabled(False)


def fake_module(head_dim):
    # ScorerPress.compress only needs module.head_dim (and layer_idx for printing)
    return SimpleNamespace(head_dim=head_dim, layer_idx=0)


def keydiff_by_loops(keys):
    """Slow reference: the formula written out for one (batch, head) at a time, in float64."""
    b, h, L, _ = keys.shape
    out = torch.empty(b, h, L, dtype=torch.float64)
    for bi in range(b):
        for hi in range(h):
            k = keys[bi, hi].double()
            units = [k[i] / max(k[i].norm().item(), 1e-6) for i in range(L)]
            anchor = sum(units) / L
            anchor_norm = max(anchor.norm().item(), 1e-6)
            for i in range(L):
                out[bi, hi, i] = -(units[i] @ anchor).item() / anchor_norm
    return out


def call_score(press, keys):
    return press.score(fake_module(keys.shape[-1]), None, keys, keys.clone(), None, {})


def call_compress(press, keys, values):
    return press.compress(fake_module(keys.shape[-1]), None, keys, values, None, {})


# ---------------------------------------------------------------- MyKeyDiffPress


def test_keydiff_shape_and_dtype():
    keys = torch.randn(2, 3, 17, 8, dtype=torch.float16)
    scores = call_score(MyKeyDiffPress(0.5), keys)
    assert scores.shape == (2, 3, 17)
    assert scores.dtype in (torch.float32, torch.float64), "compute the scores in float32 or higher"


def test_keydiff_matches_formula():
    torch.manual_seed(0)
    keys = torch.randn(2, 3, 20, 16)
    scores = call_score(MyKeyDiffPress(0.5), keys)
    torch.testing.assert_close(scores.double(), keydiff_by_loops(keys), atol=1e-5, rtol=1e-5)


def test_keydiff_normalizes_before_averaging():
    # One huge key must not dominate the average direction.
    keys = torch.zeros(1, 1, 4, 2)
    keys[0, 0, 0] = torch.tensor([1000.0, 0.0])
    keys[0, 0, 1:] = torch.tensor([0.0, 1.0])
    scores = call_score(MyKeyDiffPress(0.5), keys)
    torch.testing.assert_close(scores.double(), keydiff_by_loops(keys), atol=1e-5, rtol=1e-5)
    assert scores[0, 0, 0] > scores[0, 0, 1], "the key that differs from the others should get the highest score"


def test_keydiff_kept_positions():
    torch.manual_seed(1)
    keys = torch.randn(1, 2, 12, 8)
    values = torch.randn(1, 2, 12, 8)
    press = MyKeyDiffPress(compression_ratio=0.5)
    kept_keys, _ = call_compress(press, keys, values)
    expected = keydiff_by_loops(keys).topk(6, dim=-1).indices.sort(dim=-1).values
    for h in range(2):
        kept = sorted(
            int(torch.nonzero((keys[0, h] == kept_keys[0, h, j]).all(-1))[0]) for j in range(kept_keys.shape[2])
        )
        assert kept == expected[0, h].tolist(), f"head {h}: kept {kept}, expected {expected[0, h].tolist()}"


def test_keydiff_heads_and_batches_are_independent():
    torch.manual_seed(2)
    keys = torch.randn(2, 3, 10, 8)
    before = call_score(MyKeyDiffPress(0.5), keys)
    changed = keys.clone()
    changed[1, 2] = torch.randn(10, 8) * 5  # only batch 1, head 2 changes
    after = call_score(MyKeyDiffPress(0.5), changed)
    mask = torch.ones(2, 3, dtype=torch.bool)
    mask[1, 2] = False
    torch.testing.assert_close(after[mask], before[mask])


def test_keydiff_zero_vectors_do_not_give_nan():
    keys = torch.randn(1, 2, 6, 4)
    keys[0, 0, 3] = 0  # one zero key
    keys[0, 1] = 0  # a head whose keys are all zero
    scores = call_score(MyKeyDiffPress(0.5), keys)
    assert torch.isfinite(scores).all(), scores


# ---------------------------------------------------------------- KeepFirstLastPress


def kept_positions(press, seq_len, head_dim=4):
    # Encode the position in the tensor itself so we can read back which positions were kept.
    pos = torch.arange(seq_len, dtype=torch.float32)
    keys = pos.view(1, 1, seq_len, 1).expand(1, 2, seq_len, head_dim).clone()
    values = keys + 1000
    k, v = call_compress(press, keys, values)
    assert torch.equal(v, k + 1000), "keys and values must be selected at the same positions"
    return k[0, 0, :, 0].long().tolist()


def test_keepfirstlast_example():
    assert kept_positions(KeepFirstLastPress(n_first=2, n_last=3), 10) == [0, 1, 7, 8, 9]


def test_keepfirstlast_only_first_or_only_last():
    assert kept_positions(KeepFirstLastPress(n_first=3, n_last=0), 10) == [0, 1, 2]
    assert kept_positions(KeepFirstLastPress(n_first=0, n_last=3), 10) == [7, 8, 9]


def test_keepfirstlast_overlap_and_short_sequences():
    assert kept_positions(KeepFirstLastPress(n_first=3, n_last=3), 4) == [0, 1, 2, 3]
    assert kept_positions(KeepFirstLastPress(n_first=5, n_last=0), 3) == [0, 1, 2]
    assert kept_positions(KeepFirstLastPress(n_first=0, n_last=8), 3) == [0, 1, 2]
    assert kept_positions(KeepFirstLastPress(n_first=2, n_last=3), 5) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("kwargs", [dict(n_first=0, n_last=0), dict(n_first=-1, n_last=4), dict(n_first=2.5, n_last=4)])
def test_keepfirstlast_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        KeepFirstLastPress(**kwargs)


@pytest.mark.parametrize("n_first,n_last", [(4, 12), (0, 12), (4, 0)])
def test_keepfirstlast_shape_dtype_device_and_compact_storage(n_first, n_last):
    keys = torch.randn(1, 3, 64, 8, dtype=torch.float16)
    values = torch.randn(1, 3, 64, 8, dtype=torch.float16)
    k, v = call_compress(KeepFirstLastPress(n_first=n_first, n_last=n_last), keys, values)
    for t, src in ((k, keys), (v, values)):
        assert t.shape == (1, 3, n_first + n_last, 8)
        assert t.dtype == src.dtype and t.device == src.device
        assert t.untyped_storage().nbytes() == t.nbytes, (
            f"the result still references {t.untyped_storage().nbytes()} bytes of storage "
            f"for {t.nbytes} bytes of data: it is a view into the full tensor"
        )
    assert not math.isnan(k.float().sum().item())


# ---------------------------------------------------------------- MySnapKVPress


def tiny_attention_inputs(seq_len, batch=2, offset=0, seed=0, dtype=torch.float32):
    """
    A small random Llama attention layer (6 query heads, 2 KV heads, as Llama-3.2-3B has 24 and 8) and the inputs
    a press receives from it. The positions start at `offset`, not at 0.
    """
    torch.manual_seed(seed)
    config = LlamaConfig(hidden_size=64, num_attention_heads=6, num_key_value_heads=2, head_dim=16,
                         num_hidden_layers=4)
    module = LlamaAttention(config, layer_idx=0).eval().to(dtype)
    hidden_states = torch.randn(batch, seq_len, 64, dtype=dtype)
    cos, sin = LlamaRotaryEmbedding(config)(hidden_states, torch.arange(seq_len).expand(batch, -1) + offset)
    keys = module.k_proj(hidden_states).view(batch, seq_len, 2, 16).transpose(1, 2)
    keys, _ = apply_rotary_pos_emb(keys, keys, cos, sin)
    return module, hidden_states, keys, {"position_embeddings": (cos, sin)}


def snapkv_scores(press, module, hidden_states, keys, kwargs):
    return press.score(module, hidden_states, keys, keys.clone(), None, kwargs)


def test_snapkv_shape_and_dtype():
    module, hidden_states, keys, kwargs = tiny_attention_inputs(80, dtype=torch.float16)
    scores = snapkv_scores(MySnapKVPress(0.5, window_size=16), module, hidden_states, keys, kwargs)
    assert scores.shape == (2, 2, 80), "return one score per batch element, KV head and token"
    assert scores.dtype in (torch.float32, torch.float64), "compute the scores in float32 or higher"
    assert torch.isfinite(scores).all(), scores


@pytest.mark.parametrize("seq_len,window_size,kernel_size,offset", [(200, 64, 5, 0), (100, 16, 3, 7), (40, 8, 1, 123)])
def test_snapkv_matches_kvpress(seq_len, window_size, kernel_size, offset):
    module, hidden_states, keys, kwargs = tiny_attention_inputs(seq_len, offset=offset, seed=seq_len)
    args = (module, hidden_states, keys, kwargs)
    mine = snapkv_scores(MySnapKVPress(0.5, window_size=window_size, kernel_size=kernel_size), *args)
    reference = snapkv_scores(SnapKVPress(0.5, window_size=window_size, kernel_size=kernel_size), *args)
    w = window_size
    torch.testing.assert_close(
        mine[..., :-w].double(), reference[..., :-w].double(), atol=1e-6, rtol=1e-4,
        msg=lambda m: (
            f"the scores of the first L - w tokens differ from SnapKV (window_size={w}, kernel_size={kernel_size}, "
            f"positions starting at {offset}). Common causes: RoPE with other positions than the cos and sin of "
            "kwargs['position_embeddings'], no causal mask inside the window, a softmax over the first L - w keys "
            "instead of all L keys, averaging the query heads before the softmax, or pooling without padding.\n" + m
        ),
    )


def test_snapkv_window_is_kept():
    w = 16
    module, hidden_states, keys, kwargs = tiny_attention_inputs(60, seed=3)
    press = MySnapKVPress(0.5, window_size=w)
    scores = snapkv_scores(press, module, hidden_states, keys, kwargs)
    assert (scores[..., -w:].amin(dim=-1) > scores[..., :-w].amax(dim=-1)).all(), (
        "every score of the window must be larger than every other score of the same head"
    )
    # through ScorerPress.compress: encode the position in the values to read back which positions were kept
    values = torch.arange(60, dtype=torch.float32).view(1, 1, 60, 1).expand(2, 2, 60, 16).clone()
    _, kept_values = press.compress(module, hidden_states, keys, values, None, kwargs)
    for b in range(2):
        for h in range(2):
            kept = set(kept_values[b, h, :, 0].long().tolist())
            assert set(range(60 - w, 60)) <= kept, f"batch {b}, head {h}: the window positions were not all kept"


def test_snapkv_kv_heads_are_independent():
    w = 16
    module, hidden_states, keys, kwargs = tiny_attention_inputs(60, seed=4)
    press = MySnapKVPress(0.5, window_size=w)
    before = snapkv_scores(press, module, hidden_states, keys, kwargs)
    changed = keys.clone()
    changed[:, 1] = torch.randn_like(changed[:, 1]) * 3  # only KV head 1 changes
    after = snapkv_scores(press, module, hidden_states, changed, kwargs)
    torch.testing.assert_close(
        after[:, 0, :-w], before[:, 0, :-w],
        msg=lambda m: "changing the keys of KV head 1 changed the scores of KV head 0: each KV head must only use "
                      "the query heads of its own group\n" + m,
    )
    assert not torch.allclose(after[:, 1, :-w], before[:, 1, :-w]), "the scores of KV head 1 must depend on its keys"


# ---------------------------------------------------------------- MyPyramidKVPress


# (num_layers, seq_len, compression_ratio, window_size) combinations checked by the budget tests
BUDGET_GRID = [(n_layers, seq_len, ratio, window)
               for n_layers in (2, 3, 5, 16, 28) for seq_len in (100, 1001, 4000)
               for ratio in (0.5, 0.6, 0.75, 0.9) for window in (8, 64)]


def pyramid_budgets(press, num_layers, seq_len):
    return [press.layer_budget(i, num_layers, seq_len) for i in range(num_layers)]


def pyramid_ends(press, seq_len):
    """n, n_min and n_max as defined in the docstring of MyPyramidKVPress."""
    n = compute_n_kept(seq_len, press.compression_ratio)
    n_min = n if n <= press.window_size else press.window_size + (n - press.window_size) // press.beta
    return n, n_min, 2 * n - n_min


@pytest.mark.parametrize("budget,first,last", [(0.5, 3840, 160), (0.25, 1890, 110), (0.1, 718, 80)])
def test_pyramid_budget_lab_settings(budget, first, last):
    # Llama-3.2-3B has 28 layers: a 4000-token context at the budgets of Part 3
    press = MyPyramidKVPress(compression_ratio=1 - budget)
    budgets = pyramid_budgets(press, 28, 4000)
    n = compute_n_kept(4000, 1 - budget)
    assert (budgets[0], budgets[-1]) == (first, last), f"first and last layer: expected {first} and {last}"
    assert sum(budgets) == 28 * n, f"the 28 layers keep {sum(budgets)} tokens in total, SnapKV keeps 28 x {n}"


def test_pyramid_budget_total():
    for num_layers, seq_len, ratio, window in BUDGET_GRID:
        press = MyPyramidKVPress(compression_ratio=ratio, window_size=window)
        n = compute_n_kept(seq_len, ratio)
        total = sum(pyramid_budgets(press, num_layers, seq_len))
        assert total == num_layers * n, (
            f"{num_layers} layers, seq_len={seq_len}, compression_ratio={ratio}, window_size={window}: "
            f"the layers keep {total} tokens in total, SnapKV keeps {num_layers} x {n} = {num_layers * n}"
        )


def test_pyramid_budget_shape():
    for num_layers, seq_len, ratio, window in BUDGET_GRID:
        press = MyPyramidKVPress(compression_ratio=ratio, window_size=window)
        _, n_min, n_max = pyramid_ends(press, seq_len)
        budgets = pyramid_budgets(press, num_layers, seq_len)
        where = f"{num_layers} layers, seq_len={seq_len}, compression_ratio={ratio}, window_size={window}: {budgets}"
        assert (budgets[0], budgets[-1]) == (n_max, n_min), f"{where}: the first layer keeps n_max={n_max}, the last n_min={n_min}"
        assert all(a >= b for a, b in zip(budgets, budgets[1:])), f"{where}: the budgets must never increase"
        line = [n_max - i * (n_max - n_min) / (num_layers - 1) for i in range(num_layers)]
        assert all(abs(b - x) <= 1 for b, x in zip(budgets, line)), (
            f"{where}: every layer must be within one token of the straight line from n_max to n_min"
        )


def test_pyramid_budget_short_contexts():
    press = MyPyramidKVPress(compression_ratio=0.75, window_size=64)
    assert pyramid_budgets(press, 28, 200) == [50] * 28, "when n <= window_size, every layer keeps n tokens"
    assert MyPyramidKVPress(compression_ratio=0.5).layer_budget(0, 1, 4000) == 2000, "with a single layer, keep n"


def pyramid_module(layer_idx, num_layers, head_dim):
    # compress() needs module.layer_idx, module.config.num_hidden_layers and module.head_dim
    return SimpleNamespace(head_dim=head_dim, layer_idx=layer_idx, config=SimpleNamespace(num_hidden_layers=num_layers))


def fixed_scores(shape):
    return torch.rand(*shape, generator=torch.Generator().manual_seed(0))


@pytest.fixture
def patch_score(monkeypatch):
    """Replace score() by fixed scores, so that the compress() tests do not depend on your MySnapKVPress."""
    monkeypatch.setattr(MyPyramidKVPress, "score", lambda self, module, h, keys, *args: fixed_scores(keys.shape[:3]))


@pytest.mark.parametrize("layer_idx", [0, 2, 3])
def test_pyramid_compress_kept_positions(patch_score, layer_idx):
    num_layers, seq_len, head_dim = 4, 40, 8
    press = MyPyramidKVPress(compression_ratio=0.5, window_size=4)
    # encode the position in the tensors to read back which positions were kept
    keys = torch.arange(seq_len, dtype=torch.float32).view(1, 1, seq_len, 1).expand(2, 3, seq_len, head_dim).clone()
    values = keys + 1000
    k, v = press.compress(pyramid_module(layer_idx, num_layers, head_dim), None, keys, values, None, {})
    n = press.layer_budget(layer_idx, num_layers, seq_len)
    assert k.shape == (2, 3, n, head_dim), f"layer {layer_idx} must keep layer_budget(...) = {n} tokens in every head"
    assert torch.equal(v, k + 1000), "keys and values must be selected at the same positions"
    kept = k[..., 0].long().sort(dim=-1).values
    expected = fixed_scores((2, 3, seq_len)).topk(n, dim=-1).indices.sort(dim=-1).values
    assert torch.equal(kept, expected), "keep, in every head, the positions with the highest scores from self.score()"


def test_pyramid_compress_dtype_device_and_compact_storage(patch_score):
    keys = torch.randn(1, 3, 64, 8, dtype=torch.float16)
    values = torch.randn(1, 3, 64, 8, dtype=torch.float16)
    press = MyPyramidKVPress(compression_ratio=0.75, window_size=4)
    lengths = []
    for layer_idx in range(4):
        k, v = press.compress(pyramid_module(layer_idx, 4, 8), None, keys, values, None, {})
        for t, src in ((k, keys), (v, values)):
            assert t.dtype == src.dtype and t.device == src.device
            assert t.untyped_storage().nbytes() == t.nbytes, (
                f"the result still references {t.untyped_storage().nbytes()} bytes of storage "
                f"for {t.nbytes} bytes of data: it is a view into the full tensor"
            )
        lengths.append(k.shape[2])
    assert lengths == pyramid_budgets(press, 4, 64), f"kept {lengths} tokens per layer"
