# Lab 3: KV Cache Compression

:::danger
**Due: Thursday, December 3, 2026, 23:59**
:::

In this lab you study the **KV cache** of large language models and compress it by **eviction**: keeping only the most useful tokens. You will measure the cache, use and implement compression methods with the [kvpress](https://github.com/NVIDIA/kvpress) library, check what the compression costs in quality, and read a paper on another compression method.

| Part | Topic | Points |
|---|---|---|
| 1 | KV cache basics | 10 |
| 2 | KV cache compression with kvpress | 55 |
| 3 | Survey of KV cache compression | 35 |
| | **Total** | **100** |

Everything that is graded is marked in this document:

- **Question** (yellow box): answer it in your report.
- **Implementation** (green box): write the code, then run the given tests.

[TOC]

---

## Setup

### Requirements

- Machine with one NVIDIA GPU with at least 16 GB of memory (a T4 is enough).
- An NVIDIA driver for CUDA 12.0 or newer: `nvidia-smi` must show `CUDA Version: 12.x` or higher.
- About 25 GB of free disk space: about 6 GB for the Python environment and 16 GB for the model weights.
- A Hugging Face account with access to the gated models [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct), [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) and [google/gemma-2b](https://huggingface.co/google/gemma-2b). Request access on each model page **before** you start: approval can take a while.

You do not need to install Python, PyTorch or kvpress yourself: [uv](https://docs.astral.sh/uv/) installs everything from the lab folder.

### Install

Download `lab3.zip` from E3, then:

```bash
# 1. Install uv (once per machine), then open a new terminal so that `uv` is on your PATH
curl -LsSf https://astral.sh/uv/install.sh | sh
# without curl, use wget instead:
# wget -qO- https://astral.sh/uv/install.sh | sh

# 2. Unzip the lab folder and enter it
unzip lab3.zip
# without unzip: sudo apt install unzip, or python3 -m zipfile -e lab3.zip .
cd lab3

# 3. Create the environment (a few minutes the first time)
uv sync

# 4. Activate it
source .venv/bin/activate

# 5. Log in to Hugging Face (once per machine) with a token that has read access
hf auth login

# 6. Check the environment
python check_env.py
```

`uv sync` creates `.venv/` inside the lab folder with the exact versions pinned in `uv.lock`: Python 3.11, PyTorch 2.6.0 (CUDA 12.4 build), Transformers 5.2.0, and the kvpress snapshot shipped in the folder. The reference outputs in this document were produced with these versions, so do not `pip install` other versions of these packages into the environment.

`check_env.py` should end with `All checks passed.`:

```text
python        3.11.5
torch         2.6.0+cu124    OK
transformers  5.2.0          OK
kvpress       /home/you/lab3/kvpress/__init__.py
GPU           NVIDIA RTX A6000, 47.4 GiB, compute capability 8.6
CUDA          OK (float16 matmul on the GPU)
access        meta-llama/Llama-3.2-1B-Instruct: OK
access        meta-llama/Llama-3.2-3B-Instruct: OK
access        google/gemma-2b: OK

All checks passed.
```

Your GPU line will differ. If a check fails:

| Message | Fix |
|---|---|
| `uv: command not found` | Open a new terminal, or run `source $HOME/.local/bin/env`. |
| `ModuleNotFoundError: No module named 'torch'` | The environment is not active: run `source .venv/bin/activate` from inside `lab3/`. |
| `CUDA NOT available` | Check the GPU and the driver with `nvidia-smi`; the driver must support CUDA 12. |
| `access FAILED` | Your access request is not approved yet, or you are not logged in: run `hf auth login` again. |

**Every time you open a new terminal**, activate the environment again, and run **every command in this document from inside `lab3/`**:

```bash
cd lab3
source .venv/bin/activate
```

### The lab folder

```text
lab3/
├── check_env.py              checks the environment (see above)
├── common.py                 shared helpers: model loading, the running example
├── report_template.md        ← start your report from this template
├── part1/
│   ├── time_generation.py
│   └── profile_models.py
├── part2/
│   ├── inspect_press.py
│   ├── compare_presses.py
│   ├── knorm_example.py
│   ├── my_presses.py         ← you implement four presses here
│   ├── try_my_presses.py
│   ├── measure_cache.py      ← you complete formula_bytes() here
│   ├── run_ruler.py
│   ├── show_results.py
│   ├── tests/
│   ├── data/                 the fixed RULER subset
│   └── results_reference/    TA reference runs
├── kvpress/                  pinned snapshot of the kvpress library (read it, do not edit it)
├── evaluation/               kvpress's evaluation code, used by part2/run_ruler.py
├── pyproject.toml, uv.lock   the environment definition used by `uv sync`
└── LICENSE, README.md        kvpress's license (Apache 2.0) and a note about this folder
```

---

## Part 1: KV Cache Basics (10 points)

### 1.1 Why a KV cache?

In autoregressive generation, every new token attends to the keys and values of all earlier tokens. The KV cache stores them instead of recomputing them at every step: the **prefill** writes the keys and values of the whole prompt into the cache, and every **decode** step appends those of the new token.

#### Run it

The same model (Llama-3.2-1B) always generates 64 tokens, while we vary the **prompt length**, with `use_cache=True` and `use_cache=False`. Each measurement times the whole `generate()` call: the prefill of the prompt plus all decode steps.

```bash
python part1/time_generation.py
```

It prints a table and saves the plot to `part1/generation_time.png`. Example output on an RTX A6000:

```text
prompt   256 | use_cache=True   0.71s | use_cache=False   0.77s |  1.1x
prompt  1024 | use_cache=True   0.74s | use_cache=False   2.01s |  2.7x
prompt  2048 | use_cache=True   0.79s | use_cache=False   3.70s |  4.7x
prompt  4096 | use_cache=True   0.82s | use_cache=False   7.60s |  9.3x
```

> It may take about 5 mins on T4.

#### Question 1.1 (3 points)

:::warning
Include the plot `part1/generation_time.png` from `python part1/time_generation.py` in your report, then answer:

1. *(1 point)* How do the two curves differ in shape? Why does the gap grow with the prompt length?
2. *(1 point)* If the cache is so useful, what does it cost us? 
3. *(1 point)* To generate the next token, the model needs the keys and values of all previous tokens. Why doesn't it also need to cache their queries?
:::

<!-- ### 1.2 The size of the KV cache

| Symbol | Meaning | Field in the model's config |
|---|---|---|
| $L$ | sequence length: number of tokens in the cache | — |
| $N$ | number of layers | `num_hidden_layers` |
| $H_q$ | number of attention (query) heads | `num_attention_heads` |
| $H_{kv}$ | number of key/value heads | `num_key_value_heads` |
| $d_h$ | dimension of one head | `head_dim` (if absent: `hidden_size / num_attention_heads`) |
| $b$ | batch size | — |
| $p$ | bytes per element (2 for float16) | — |

| Variant | KV cache size (bytes) |
|---|---|
| Multi-Head Attention (MHA) | $2 \times N \times H \times d_h \times L \times b \times p$ |
| Multi-Query Attention (MQA) | $2 \times N \times d_h \times L \times b \times p$ |
| Grouped-Query Attention (GQA) | $2 \times N \times H_{kv} \times d_h \times L \times b \times p$ |

The factor $2$ counts keys and values. -->

### 1.2 The size of the KV cache

$$\text{KV cache size (bytes)} = 2Nb \times \underbrace{L}_{\text{cached tokens}} \times \underbrace{H_{kv}}_{\text{KV heads}} \times \underbrace{d_h}_{\text{head dimension}} \times \underbrace{p}_{\text{bytes per element}}$$

The factor $2$ counts keys and values. The attention variant sets $H_{kv}$: MHA has $H_{kv} = H_q$, GQA has $1 < H_{kv} < H_q$, and MQA has $H_{kv} = 1$. In the figure, 8 query heads share 8, 4 and 1 key/value heads.


![Multi-head, grouped-query and multi-query attention](https://hackmd.io/_uploads/SyjV4agRMe.png)


| Symbol | Meaning | Field in the model's config |
|---|---|---|
| $N$ | number of layers | `num_hidden_layers` |
| $H_q$ | number of attention (query) heads | `num_attention_heads` |
| $H_{kv}$ | number of key/value heads | `num_key_value_heads` |
| $d_h$ | dimension of one head | `head_dim` (if absent: `hidden_size / num_attention_heads`) |

In this lab $b = 1$ and $p = 2$ (float16).

### 1.3 Run real models: identify their attention variant and check the formula

We load four models. For each one, the script prints the fields of its config that matter for the KV cache, runs a 1024-token prefill, and measures the KV cache. It then measures the cache for 1024 to 8192 tokens and saves the plot to `part1/kv_cache_size.png`.

We measure only the key/value tensors in the cache (their `.nbytes`), which is exactly what the formula in 1.2 counts. This is much smaller than the total shown by `nvidia-smi`, which also includes the model weights, temporary tensors, the CUDA context and memory reserved by PyTorch.

```bash
python part1/profile_models.py
```

Example output (first model):

```text
meta-llama/Llama-3.2-3B-Instruct
  config: num_hidden_layers=28, num_attention_heads=24, num_key_value_heads=8, head_dim=128
  cache after a 1024-token prefill: 28 layers, keys (1, 8, 1024, 128), values (1, 8, 1024, 128), dtype torch.float16
  measured KV cache size: 112.0 MiB
```

#### Question 1.3a (2 points)

:::warning
Which attention variant (MHA, MQA or GQA) does each model use? Justify your answer using its config and the shape of its cached keys.

| Model | Variant | Reason |
|---|---|---|
| Llama-3.2-3B | | |
| Gemma-2B | | |
| SmolLM2-1.7B | | |
| Llama-3.2-1B | | |
:::

#### Question 1.3b (3 points)

:::warning
For each model, take the variant you chose in 1.3a, use the $H_{kv}$ of that variant in the formula of 1.2 with the numbers from its config, and compute the KV cache size at 1024 tokens. Does it match the measured size? If not, check your answer to 1.3a.

| Model | Your computation (MiB) | Measured (MiB) | Match? |
|---|---|---|---|
| Llama-3.2-3B | | | |
| Gemma-2B | | | |
| SmolLM2-1.7B | | | |
| Llama-3.2-1B | | | |
:::

#### Question 1.3c (2 points)

:::warning
Look at `part1/kv_cache_size.png`.

1. *(1 point)* Every line is straight. What does its slope represent?
2. *(1 point)* SmolLM2-1.7B and Llama-3.2-1B have a similar number of parameters. Why is SmolLM2's KV cache about 6 times larger?
:::

### 1.4 Wrap-up: which term this lab compresses

$$\text{KV bytes} = 2Nb \times \underbrace{L}_{\text{this lab: eviction}} \times \underbrace{H_{kv} \times d_h}_{\text{architecture (1.2)}} \times p$$

- **$H_{kv}$, $d_h$**: fixed by the model architecture (MHA → GQA → MQA); in most cases they are not changed after training.
- **$L$ (how many tokens are kept)**: Part 2 reduces $L$ by **evicting** unimportant tokens: it uses the eviction methods in the `kvpress` library and implements four of them.
- **Part 3**: you read one paper on another method: another way to evict tokens, a method that reduces $p$ (quantization), $d_h$ (low rank) or $N$ (sharing across layers), or one that changes where the cache is stored.

---

## Part 2: KV Cache Compression with kvpress (55 points)

We use [kvpress](https://github.com/NVIDIA/kvpress) to reduce $L$, the number of cached tokens.

### Running example

Throughout this part we use a made-up logbook that contains one invented fact, a station identifier. Because the identifier is invented, the model can only answer from the context. The logbook, the question and the helper `ask(pipe, context, press)` are defined in `common.py`. All Part 2 scripts use Llama-3.2-3B-Instruct in float16.

### 2.1 How kvpress works (not graded)

A press compresses the cache during the context prefill: in every layer, right after attention, it receives that layer's keys and values and returns the ones to keep. The question is processed afterwards, so the press never sees it (except in 2.6). You write a press in one of two ways:

| Subclass | You implement | kvpress does for you |
|---|---|---|
| `ScorerPress` | `score(...)`: one score per KV head and token, shape `(B, H_kv, L)`; higher means keep | keep the top `(1 - compression_ratio) · L` tokens per head |
| `BasePress` | `compress(...)`: the kept keys and values, each `(B, H_kv, L_kept, d_h)` | nothing else |

Both receive the attention layer `module`, `hidden_states`, `keys` and `values` of shape `(B, H_kv, L, d_h)` (keys with RoPE applied), `attentions` (always `None` here) and `kwargs`.

### 2.2 Use existing presses (3 points)

A **press** defines a KV compression method:

```python
answer = pipe(context, question=question, press=press, max_new_tokens=64)["answer"]
```

- `press=None`: full-cache baseline.
- `compression_ratio`: fraction **removed**; `0.8` keeps about 20%.

| Press | What it keeps |
|---|---|
| `KnormPress` | Keys with the smallest L2 norms |
| `SnapKVPress` | Tokens with high attention-based scores from the final 64 context tokens, plus that window |
| `StreamingLLMPress` | The first 4 tokens and the most recent tokens (the eviction rule of StreamingLLM) |

```bash
python part2/compare_presses.py
```

```text
            press  compression_ratio kept                                                                       answer  correct
       full cache                0.0 100%                                                                      5831-TV     True
       KnormPress                0.5  50%                                                                      5831-TV     True
      SnapKVPress                0.5  50%                                                                         5832    False
StreamingLLMPress                0.5  50%                                                                      5831-TV     True
       KnormPress                0.8  20%                                                                      5831-TV     True
      SnapKVPress                0.8  20%                                               I don't have that information.    False
StreamingLLMPress                0.8  20% I don't have any information about Kestrel Island or its station identifier.    False
```

You can try other settings, e.g. `--ratios 0.5 0.8 0.9` or `--position end` (where the fact is in the logbook).

#### Question 2.2 (3 points)

:::warning
Which settings failed on this example, and why does that fit how each press chooses the tokens it keeps?
:::

### 2.3 Write your own presses (32 points)

Each press is graded with its tests in `part2/tests/`.

#### 2.3.1 Example: `KnormPress` (not graded)

Knorm keeps keys with the **smallest L2 norms**, so `score()` returns the **negative norm**. Compute in float32 to reduce ties caused by float16 rounding. Read `part2/knorm_example.py`, then run it:

```bash
python part2/knorm_example.py
```

```text
norms:     [3.0, 1.0, 2.8284270763397217, 0.5, 5.0, 1.0]
scores:    [-3.0, -1.0, -2.8284270763397217, -0.5, -5.0, -1.0]
kept keys: [[0.0, 0.5], [1.0, 0.0], [0.0, 1.0]]

MyKnormPress(0.5): 5831-TV
KnormPress(0.5):   5831-TV
```

#### 2.3.2 `MyKeyDiffPress` (6 points)

KeyDiff favors keys whose directions differ from the average. For each batch element and KV head:

$$\bar{k} = \frac{1}{L} \sum_{i=1}^{L} \frac{k_i}{\lVert k_i \rVert_2}, \qquad s_i = -\cos(k_i, \bar{k}) = -\frac{k_i \cdot \bar{k}}{\lVert k_i \rVert_2 \, \lVert \bar{k} \rVert_2}$$

:::success
**Implement `MyKeyDiffPress.score()` in `part2/my_presses.py`.**

- Input: float16 `keys` of shape `(B, H_kv, L, d_h)`.
- Output: float32 or higher scores of shape `(B, H_kv, L)`.
- Normalize keys **before** averaging along the sequence dimension; keep batches and heads independent.
- Handle zero vectors without `NaN` (e.g. clamp norms).

Implement the scorer only, without calling kvpress's built-in `KeyDiffPress`; block-wise compression from the original paper is outside this exercise.

**When you are done**, run its public tests:

```bash
python -m pytest part2/tests -q -k keydiff
```

All must pass: the last line should read `6 passed, 29 deselected`. A failing test prints its name and the failing check. You can ignore the `DeprecationWarning` from the `fire` package.
:::

#### 2.3.3 `KeepFirstLastPress` (4 points)

Subclass `BasePress` to keep fixed counts `n_first` and `n_last`, rather than a compression ratio:

```text
positions:  0 1 2 3 4 5 6 7 8 9
n_first=2, n_last=3
kept:       0 1           7 8 9
```

:::success
**Implement `KeepFirstLastPress.compress()` in `part2/my_presses.py`.** Argument checks are provided.

- Keep $[0, n_\text{first})$ and $[L - n_\text{last}, L)$ in original order.
- For short inputs, keep overlapping positions only once.
- Select the same positions in K and V.
- Return tensors with compact storage, not views into the full tensors: a view keeps the whole original tensor in memory, so nothing would be saved.

**When you are done**, run its public tests:

```bash
python -m pytest part2/tests -q -k keepfirstlast
```

All must pass: `9 passed, 26 deselected`.
:::

#### 2.3.4 `MySnapKVPress` (14 points)

SnapKV scores each token by the attention it receives from the last $w$ tokens of the context (the *window*, `window_size` $= 64$). For each batch element and KV head, with $Q_w$ the queries of the window, $K$ all $L$ keys and $g$ the query heads that share the KV head:

$$s = \operatorname{mean}_{g}\ \operatorname{pool}\Big(\operatorname{mean}_{\text{window}}\ \operatorname{softmax}\big(Q_w K^\top / \sqrt{d_h}\big)\Big)$$

restricted to the first $L - w$ keys, where `pool` is an average pooling of width `kernel_size` $= 5$ along the sequence. The window itself is always kept.

The press receives the keys and values of the layer but **not the queries**, so `score()` must recompute the queries of the window from `hidden_states`.

:::success
**Implement `MySnapKVPress.score()` in `part2/my_presses.py`.** The steps are in the TODO comment.

- Queries: apply `module.q_proj` to the last $w$ hidden states, then RoPE with the last $w$ rows of the `cos` and `sin` in `kwargs["position_embeddings"]` (`apply_rotary_pos_emb` is imported for you). Do not compute the positions yourself: the context does not always start at position 0.
- Llama-3.2-3B has 24 query heads and 8 KV heads: expand the keys to the query heads (`repeat_kv`), and return one score per KV head, shape `(B, H_kv, L)`, in float32.
- A window query must not see the keys after it (causal mask); the softmax runs over all $L$ keys.
- Give the window scores larger than every other score, so that it is always kept.

Do not call kvpress's `SnapKVPress` or `kvpress.utils.get_query_states`.

**When you are done**, run its public tests:

```bash
python -m pytest part2/tests -q -k snapkv
```

All must pass: `6 passed, 29 deselected`. The tests run a small random Llama attention layer on the CPU and compare your scores with kvpress's `SnapKVPress`.
:::

#### 2.3.5 `MyPyramidKVPress` (8 points)

PyramidKV keeps SnapKV's scores but gives the first layers more tokens than the last ones, with the same total as SnapKV. `MyPyramidKVPress` **subclasses your `MySnapKVPress`**: it inherits `score()` and overrides `compress()`, because the number of kept tokens is decided in `compress()`, not in `score()`.

With $N$ layers and $n$ = `compute_n_kept(seq_len, compression_ratio)` (the tokens SnapKV keeps in every layer):

$$n_\text{min} = w + \left\lfloor \frac{n - w}{\beta} \right\rfloor \ (= n \text{ if } n \le w), \qquad n_\text{max} = 2n - n_\text{min}$$

The first layer keeps $n_\text{max}$ tokens, the last one $n_\text{min}$, and the layers in between decrease linearly ($\beta = 20$). For example, with 28 layers and a 4000-token context at `compression_ratio=0.5`: $n = 2000$, $n_\text{min} = 64 + \lfloor 1936 / 20 \rfloor = 160$ and $n_\text{max} = 3840$.

:::success
**Implement `MyPyramidKVPress.layer_budget()` and `MyPyramidKVPress.compress()` in `part2/my_presses.py`.** Argument checks are provided (`compression_ratio` must be 0 or between 0.5 and 1, so that $n_\text{max} \le L$).

- `layer_budget(layer_idx, num_layers, seq_len)`: the number of tokens of one layer. The budgets never increase from one layer to the next, every layer is within one token of the straight line from $n_\text{max}$ to $n_\text{min}$, and the budgets of all layers add up to **exactly** $N \cdot n$, the total of SnapKV.
- `compress()`: get the scores with `self.score(...)`, and keep in every head the `layer_budget(module.layer_idx, module.config.num_hidden_layers, L)` positions with the highest scores. Same positions in K and V, compact storage.

**When you are done**, run its public tests:

```bash
python -m pytest part2/tests -q -k pyramid
```

All must pass: `10 passed, 25 deselected`. The tests of `compress()` replace `score()` with fixed scores, so they do not depend on your `MySnapKVPress`.
:::

`MyPyramidKVPress` is not used in 2.5.

#### Try your presses

Once your presses pass their tests, run them on the running example (a press you have not implemented yet is skipped):

```bash
python part2/try_my_presses.py
```

```text
MyKeyDiffPress(0.5): 5831-TV
MyKeyDiffPress(0.8): 5831-TV

KeepFirstLastPress(4, 252), fact at the beginning: I don't have any information about Kestrel Island or its station identifier.
KeepFirstLastPress(4, 252), fact at the middle   : I don't have any information about Kestrel Island or its station identifier.
KeepFirstLastPress(4, 252), fact at the end      : 5831-TV

MySnapKVPress(0.5): 5832
MySnapKVPress(0.8): I don't have that information.

MyPyramidKVPress(0.5): 5831
MyPyramidKVPress(0.8): KI-1

MyPyramidKVPress(0.5), tokens kept per layer after the prefill of 1483 context tokens:
  layers  0- 6: 1385 1337 1290 1242 1194 1146 1099
  layers  7-13: 1051 1003  956  908  860  813  765
  layers 14-20:  717  669  622  574  526  479  431
  layers 21-27:  383  336  288  240  192  145   97
  total: 20748 tokens, 81.0469 MiB; MySnapKVPress(0.5): 741 tokens in every layer, 81.0469 MiB
```

`MySnapKVPress` gives the same answers as kvpress's `SnapKVPress` in 2.2. After the prefill, the first layer of `MyPyramidKVPress` keeps almost the whole context and its last layer little more than the window, and its cache has the same size as `MySnapKVPress`'s.

### 2.4 Measure the cache size (5 points)

We measure the K/V `.nbytes` **after context prefill and compression, before the question**, with the same context and model for every press.

:::success
**Complete `formula_bytes()` in `part2/measure_cache.py`** using the Part 1 formula (GQA, batch size 1, float16).

**When you are done**, run its public tests, then the script:

```bash
python -m pytest part2/tests -q -k formula_bytes
python part2/measure_cache.py
```

The tests must pass (`4 passed, 31 deselected`).

**Grading (5 points):** `formula_MiB` must equal `measured_MiB` in every row of the table printed by `measure_cache.py`; include the table in your report.
:::

Expected table:

```text
                     press    L  L_kept  formula_MiB  measured_MiB  kept_fraction  saving
                full cache 1483    1483     162.2031      162.2031         1.0000  0.0000
       MyKeyDiffPress(0.5) 1483     741      81.0469       81.0469         0.4997  0.5003
KeepFirstLastPress(4, 252) 1483     256      28.0000       28.0000         0.1726  0.8274
```

### 2.5 Check the quality with RULER (7 points)

We use [RULER](https://arxiv.org/abs/2404.06654) to check how well the model still uses long-context information after compression. Its tasks (retrieval, variable tracking, aggregation and QA) can be generated at any length and are scored by string matching.

**This lab:** 64 fixed examples, 16 each from `niah_single_2`, `vt`, `fwe` and `qa_1`, at a nominal length of 4K tokens (`part2/data/ruler_4k_subset.json`). Scores are per task, in percent: QA checks whether any reference answer appears in the prediction, the other tasks count the fraction of reference answers found.

Use this small subset to observe degradation, not to rank methods with close scores.

`part2/run_ruler.py` registers your `MyKeyDiffPress` and `MySnapKVPress` as `my_keydiff` and `my_snapkv` and runs the fixed subset. Each run writes `predictions.csv`, `metrics.json` and `config.yaml` under `part2/results/`. `part2/show_results.py` prints your runs next to the TA references in `part2/results_reference/`.

```bash
python part2/run_ruler.py --press_name my_keydiff --compression_ratio 0.5
python part2/run_ruler.py --press_name my_snapkv --compression_ratio 0.5
python part2/show_results.py
```
<!--
```text
RULER 4K, 64 examples (string match, %)
               no_press (0.00)  knorm (0.50)  my_keydiff (0.50)  my_snapkv (0.50)
fwe                      93.75         87.50              85.42             87.50
niah_single_2           100.00         68.75             100.00             50.00
qa_1                     87.50         50.00              75.00             87.50
vt                       87.50         85.00              85.00             23.75
average                  92.19         72.81              86.36             62.19
```
-->

Each run takes about 6 minutes on a T4, including loading the model. Correct presses give the same or nearly the same `my_keydiff` and `my_snapkv` columns (tiny floating-point differences in the scores can change a few kept tokens).

#### Question 2.5 (7 points)

:::warning
1. *(3 points)* Run `my_keydiff` and `my_snapkv` at `compression_ratio=0.5` and include the table printed by `show_results.py` in your report.
2. *(4 points)* Compare your two presses with the full cache and `knorm` task by task. Which press loses the most on which task, and what is one possible reason?
:::

### 2.6 What if the press sees the question? (8 points)

With `--query_aware`, `run_ruler.py` appends the question to the context: the question is prefilled, and compressed, together with the context, and only the answer is generated after the compression. For SnapKV, the window (the last 64 tokens) then contains the question.

```bash
python part2/run_ruler.py --press_name my_snapkv --compression_ratio 0.5 --query_aware
python part2/run_ruler.py --press_name my_keydiff --compression_ratio 0.5 --query_aware
python part2/show_results.py
```

In the table printed by `show_results.py`, the runs marked `aware` are the question-aware ones.

<!-- ```texts
RULER 4K, 64 examples (string match, %)
               no_press (0.00)  knorm (0.50)  my_keydiff (0.50)  my_snapkv (0.50)  my_snapkv (0.50, aware)  my_keydiff (0.50, aware)
fwe                      93.75         87.50              85.42             87.50                    87.50                     81.25
niah_single_2           100.00         68.75             100.00             50.00                   100.00                    100.00
qa_1                     87.50         50.00              75.00             87.50                    87.50                     81.25
vt                       87.50         85.00              85.00             23.75                    63.75                     83.75
average                  92.19         72.81              86.36             62.19                    84.69                     86.56
```
-->

#### Question 2.6 (8 points)

:::warning
1. *(2 points)* Include the table printed by `show_results.py` with your four runs.
2. *(3 points)* Which of your two presses gains more from seeing the question? Explain why from how each press scores the tokens.
3. *(3 points)* Give one realistic use of an LLM in which the question is not known when the context is compressed, and explain what would go wrong there with a question-aware cache.
:::

---

<!-- ## Part 3: Survey of KV Cache Compression (35 points)

In this part you read **one paper** on KV cache compression and survey it in the Part 3 section of your report.

### 3.1 Choose one paper

Choose any paper on KV cache compression that has a public PDF, and give its link in your report. The following papers are **not allowed**:

- SnapKV, PyramidKV and KeyDiff (you implemented them in Part 2);
- every paper in the table *Key Papers in KV Cache Compression* (lecture slides, p. 14);
- every paper in the *Additional Works* section of the lecture slides.

The paper can evict tokens in another way, reduce another term of the formula in 1.4, or change where the cache is stored. Two reviews of the field can help you choose: L. Shi et al. *Keep the Cost Down: A Review on Methods to Optimize LLM's KV-Cache Consumption.* COLM 2024 ([arXiv:2407.18003](https://arxiv.org/abs/2407.18003)), and H. Li et al. *A Survey on Large Language Model Acceleration based on KV Cache Management.* TMLR 2025 ([arXiv:2412.19442](https://arxiv.org/abs/2412.19442)).


### 3.2 Summarize the paper

First state the **type** of the method: eviction, quantization, low-rank projection, sharing across layers, offloading, or a combination of these (say which). Your summary must then cover the points below. You do not have to follow this format or this order, as long as every point is covered.

1. **Where the saving comes from** *(4 points)*: which term or terms of the formula in 1.4 the method reduces ($L$, $p$, $d_h$ or $N$), at which stage (prefill, decoding or both), and by how much in the paper's main setting. If it does not reduce the size of the cache, say what it moves out of GPU memory or avoids reading.
2. **Method** *(7 points)*: how the method works: the key idea, and the equation or algorithm step that decides which keys and values are kept, or how they are stored.
3. **Assumptions** *(4 points)*: what the method needs in order to work. Does it see the question (query-aware or query-agnostic, see 2.6)? Does it need training, calibration data or changes to the model? Does it need its own attention kernel?
4. **Actual memory saving** *(4 points)*: whether the compression reported in the paper really frees GPU memory. Some implementations only hide the dropped entries during attention and keep the full cache (as kvpress's `AdaKVPress` does, with masks); others move part of the cache to the CPU instead of removing it. Also count the extra data the method stores (scales, indices, projections) and compare it with what it saves.
5. **Experiments and fairness** *(5 points)*: the models, benchmarks, context lengths and baselines of the paper, and one main result. Then judge whether the comparison is fair: do the compared methods use the same memory, the same model and the same setting (query-aware or query-agnostic)?
6. **Limitations** *(3 points)*: one limitation the authors state, and one they do not.

For every number you report, give the table or figure of the paper it comes from.

**Length**: 800–1,200 words in English, or 1,500–2,200 characters in Chinese. Equations, tables and references do not count.

### 3.3 Relate it to Part 2

Answer the version that matches your paper.

1. **Compared with Part 2**
   - *An eviction paper (it reduces $L$ by choosing which tokens to drop, alone or combined with other methods)*: compare it with your `MySnapKVPress` and `MyKeyDiffPress`. What information does each use to choose the tokens, and what is one kind of token it would keep that they would drop (or the reverse)? On which task of 2.5 would you expect it to do better, and why?
   - *Any other paper*: at the same memory as the method (for example 4× smaller than the full cache), eviction keeps 25% of the tokens. What does each approach lose? Use the paper's numbers if it compares with an eviction method.
2. **Combined with another method**
   - *An eviction paper*: combine it with 4-bit quantization of the keys and values it keeps.
   - *Any other paper*: combine it with your `MyKeyDiffPress` or `MySnapKVPress`.

   Do the savings multiply? Discuss what each method assumes about the cache the other produces, and what could go wrong (for example, eviction scores computed from quantized keys). With the formula of 1.4, estimate the KV cache size of the combination for Llama-3.2-3B with a 4096-token context, and compare it with the full cache.

#### Question 3 (35 points)

:::warning
Write 3.2 and 3.3 in the Part 3 section of your report, in your own words, and cite the paper.

- 3.2 *(27 points)*: as given for each point.
- 3.3 *(8 points)*: 3 for the comparison with Part 2, 5 for the combination.

Points go to specific, checkable statements (an equation, a number with the table it comes from, a concrete failure case), not to summaries that would fit any paper.
:::

-->

## Part 3: Survey of KV Cache Compression (35 points)

In this part you read **one paper** on KV cache compression and survey it in the Part 3 section of your report (at most 3 pages).

- **3.1 Choose one paper** with a public PDF that is not in the table of the Part 3 instructions (classic papers and papers covered in the lectures).
- **3.2 Summarize the paper** *(35 points)*: why you chose it, where the saving comes from, the method, its assumptions, the experiments and whether they are fair, a comparison with a method from the course, its strengths and weaknesses, and your rating of the paper.

<!--
- **3.3 Relate it to Part 2** *(8 points)*: compare it with your `MySnapKVPress` / `MyKeyDiffPress`, and estimate the KV cache size when it is combined with another method.
-->

:::warning
The full instructions, the grading and the **required report format** are in **[Part 3 instructions (PDF)](https://drive.google.com/file/d/1dIzHg7HS5xOPSAlnggNDouCueSsOhHTG/view?usp=sharing)**. Read the PDF before you start: this page is only a summary.
:::

---

## Submission

Submit one zip file with this structure:

```text
Lab3_<student_id>.zip
├── report.pdf
└── part2/
    ├── my_presses.py           ← 2.3.2–2.3.5
    ├── measure_cache.py        ← 2.4
    └── results/                written by run_ruler.py (2.5 and 2.6)
        ├── ruler__4096-part2-subset-64__meta-llama--Llama-3.2-3B-Instruct__my_keydiff__0.50/
        │   ├── config.yaml
        │   ├── metrics.json
        │   └── predictions.csv
        ├── ruler__4096-part2-subset-64__meta-llama--Llama-3.2-3B-Instruct__my_snapkv__0.50/
        ├── ruler__4096-part2-subset-64__meta-llama--Llama-3.2-3B-Instruct__my_snapkv__0.50__query_aware/
        └── ruler__4096-part2-subset-64__meta-llama--Llama-3.2-3B-Instruct__my_keydiff__0.50__query_aware/
```

Every run folder contains the three files that `run_ruler.py` writes (`config.yaml`, `metrics.json`, `predictions.csv`). Copy the folders as they are; other runs you made may stay in `results/`.

Write your report from `report_template.md` in the lab folder: it has a heading for every question and ends with this checklist. `report.pdf` contains:

| Part | What to include |
|---|---|
| 1 | Your answers to Questions 1.1, 1.3a, 1.3b and 1.3c, with the plots `part1/generation_time.png` and `part1/kv_cache_size.png` |
| 2 | The table printed by `compare_presses.py` and your answer to Question 2.2; the table printed by `measure_cache.py` (2.4); the tables printed by `show_results.py` and your answers to Questions 2.5 and 2.6 |
| 3 | Your survey of one paper, with the link to the paper |

The code of 2.3 and 2.4 is graded with the tests in `part2/tests/`: do not change the class names or the signatures in `my_presses.py` and `measure_cache.py`.

## Grading summary

| Item | Points |
|---|---|
| Question 1.1 | 3 |
| Question 1.3a | 2 |
| Question 1.3b | 3 |
| Question 1.3c | 2 |
| Question 2.2 | 3 |
| 2.3.2 `MyKeyDiffPress` (tests) | 6 |
| 2.3.3 `KeepFirstLastPress` (tests) | 4 |
| 2.3.4 `MySnapKVPress` (tests) | 14 |
| 2.3.5 `MyPyramidKVPress` (tests) | 8 |
| 2.4 `formula_bytes()` | 5 |
| Question 2.5 | 7 |
| Question 2.6 | 8 |
| Question 3: 3.2 summary of the paper | 35 |
| **Total** | **100** |

## Penalty

* Late submission: -10% per day
* Wrong zip name or folder structure: -5 points
