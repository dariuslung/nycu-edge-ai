"""
Part 2: your own kvpress presses.

Fill in the TODOs below:
  - MyKeyDiffPress.score()                                  (Part 2.3.2 of the lab spec)
  - KeepFirstLastPress.compress()                           (Part 2.3.3 of the lab spec)
  - MySnapKVPress.score()                                   (Part 2.3.4 of the lab spec)
  - MyPyramidKVPress.layer_budget() and .compress()         (Part 2.3.5 of the lab spec)

Check your work, from the lab root:  python -m pytest part2/tests -q

Everything outside the TODO blocks is provided; do not change the class names or signatures,
because the tests and run_ruler.py import them.
"""

import math
from dataclasses import dataclass
from fractions import Fraction

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

from kvpress import BasePress, ScorerPress
from kvpress.utils import compute_n_kept


@dataclass
class MyKeyDiffPress(ScorerPress):
    """
    KeyDiff scorer: keep the tokens whose key direction differs most from the average key direction.

    For every batch element and every KV head separately, with L the sequence length:
        k_bar = (1 / L) * sum_i  k_i / ||k_i||
        s_i   = -cosine(k_i, k_bar)
    A higher score means "keep".
    """

    compression_ratio: float = 0.0

    def score(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs,
    ) -> torch.Tensor:
        """
        keys: (batch, num_kv_heads, seq_len, head_dim), float16 in this lab.
        Returns scores of shape (batch, num_kv_heads, seq_len) in float32 (or higher).
        """
        k = keys.float()
        k_unit = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-12)       # zero vectors stay 0, no NaN
        k_bar = k_unit.mean(dim=2, keepdim=True)                          # (B, H_kv, 1, d_h)
        cos = (k_unit * k_bar).sum(dim=-1) / k_bar.norm(dim=-1).clamp_min(1e-12)
        return -cos


@dataclass
class KeepFirstLastPress(BasePress):
    """
    Keep the first `n_first` and the last `n_last` positions of the context, drop everything in between.

    Example: seq_len = 10, n_first = 2, n_last = 3  ->  keep positions 0 1 7 8 9
    """

    n_first: int = 4
    n_last: int = 252

    def __post_init__(self):
        for name in ("n_first", "n_last"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        if self.n_first == 0 and self.n_last == 0:
            raise ValueError("n_first and n_last cannot both be 0")

    def compress(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        keys, values: (batch, num_kv_heads, seq_len, head_dim).
        Returns the kept keys and values, each of shape (batch, num_kv_heads, n_kept, head_dim).
        """
        seq_len = keys.shape[2]
        first = torch.arange(min(self.n_first, seq_len), device=keys.device)
        last = torch.arange(max(seq_len - self.n_last, 0), seq_len, device=keys.device)
        idx = torch.unique(torch.cat([first, last]))                      # sorted, overlaps kept once
        # advanced indexing copies, so the result owns compact storage
        return keys[:, :, idx].contiguous(), values[:, :, idx].contiguous()


@dataclass
class MySnapKVPress(ScorerPress):
    """
    SnapKV scorer: keep the tokens that the last `window_size` tokens (the window) attend to the most.

    For every batch element and every KV head separately, with L the sequence length and w the window size:
      1. Recompute the queries of the window (the press only receives keys and values).
      2. Attention of the window queries over all L keys, causal inside the window, softmax over the L keys.
      3. Average over the w window queries, smooth along the sequence with an average pooling of `kernel_size`,
         and average over the query heads that share the KV head (GQA).
      4. The window itself is always kept.
    A higher score means "keep".
    """

    compression_ratio: float = 0.0
    window_size: int = 64
    kernel_size: int = 5

    def score(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs,
    ) -> torch.Tensor:
        """
        hidden_states: (batch, seq_len, hidden_size), the input of this attention layer.
        keys: (batch, num_kv_heads, seq_len, head_dim), RoPE already applied.
        kwargs["position_embeddings"]: (cos, sin), each (batch, seq_len, head_dim).
        module: the attention layer: module.q_proj, module.head_dim, module.config.num_attention_heads,
                module.config.num_key_value_heads.
        Returns scores of shape (batch, num_kv_heads, seq_len) in float32 (or higher).
        """
        w = self.window_size
        bsz, num_kv_heads, seq_len, head_dim = keys.shape
        num_heads = module.config.num_attention_heads
        assert seq_len > w, f"the sequence ({seq_len} tokens) must be longer than the window ({w})"
        cos, sin = kwargs["position_embeddings"]
        q = module.q_proj(hidden_states[:, -w:]).view(bsz, w, num_heads, head_dim).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos[:, -w:], sin[:, -w:])

        k = repeat_kv(keys, num_heads // num_kv_heads)
        logits = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(head_dim)            # (B, H, w, L)
        # window query j sits at position L - w + j: it must not see the keys after it
        future = torch.triu(torch.ones(w, seq_len, dtype=torch.bool, device=logits.device), diagonal=seq_len - w + 1)
        attn = torch.softmax(logits.float().masked_fill(future, float("-inf")), dim=-1)
        attn = attn[..., :-w]                                                         # (B, H, w, L - w)

        scores = attn.mean(dim=-2)                                                    # (B, H, L - w)
        scores = F.avg_pool1d(scores, kernel_size=self.kernel_size, padding=self.kernel_size // 2, stride=1)
        scores = scores.view(bsz, num_kv_heads, num_heads // num_kv_heads, seq_len - w).mean(dim=2)
        # the window is always kept: give it a score above every other one
        return F.pad(scores, (0, w), value=scores.max().item() + 1)


@dataclass
class MyPyramidKVPress(MySnapKVPress):
    """
    PyramidKV: SnapKV's scores, but the first layers keep more tokens than the last ones.

    With N layers and n = compute_n_kept(seq_len, compression_ratio), the tokens SnapKV keeps in every layer:
        n_min = window_size + (n - window_size) // beta   tokens in the last layer (n if n <= window_size)
        n_max = 2 * n - n_min                             tokens in the first layer
    and the layers in between decrease linearly, so that the N layers keep N * n tokens in total, as SnapKV.
    """

    compression_ratio: float = 0.5
    beta: int = 20

    def __post_init__(self):
        super().__post_init__()
        if not (self.compression_ratio == 0 or 0.5 <= self.compression_ratio < 1):
            raise ValueError(f"compression_ratio must be 0 or in [0.5, 1), got {self.compression_ratio}")
        if isinstance(self.beta, bool) or not isinstance(self.beta, int) or self.beta < 1:
            raise ValueError(f"beta must be an integer >= 1, got {self.beta!r}")

    def layer_budget(self, layer_idx: int, num_layers: int, seq_len: int) -> int:
        """Number of tokens layer `layer_idx` (0 .. num_layers - 1) keeps out of `seq_len`."""
        n = compute_n_kept(seq_len, self.compression_ratio)
        if num_layers == 1:
            return n
        w = self.window_size
        n_min = n if n <= w else w + (n - w) // self.beta
        n_max = 2 * n - n_min
        # exact rational on the line from n_max (layer 0) to n_min (last layer); b_i + b_{N-1-i} = 2n exactly,
        # so rounding to nearest keeps the total at num_layers * n
        budget = Fraction((num_layers - 1 - layer_idx) * n_max + layer_idx * n_min, num_layers - 1)
        return round(budget)

    def compress(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        keys, values: (batch, num_kv_heads, seq_len, head_dim).
        module.layer_idx is this layer's index, module.config.num_hidden_layers the number of layers.
        Returns the kept keys and values, each of shape (batch, num_kv_heads, layer_budget(...), head_dim).
        """
        if self.compression_ratio == 0:
            return keys, values
        scores = self.score(module, hidden_states, keys, values, attentions, kwargs)
        seq_len = keys.shape[2]
        budget = self.layer_budget(module.layer_idx, module.config.num_hidden_layers, seq_len)
        indices = scores.topk(budget, dim=-1).indices.unsqueeze(-1).expand(-1, -1, -1, keys.shape[-1])
        return keys.gather(2, indices).contiguous(), values.gather(2, indices).contiguous()
