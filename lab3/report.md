# Lab 3: KV Cache Compression — Report

- **Name**: 龍偉亮
- **Student ID**: 314561005
- **GPU** (the one you ran the lab on): NVIDIA GeForce RTX 4090 (24 GB)

---

## Part 1: KV Cache Basics

### Question 1.1 (3 points)

![Generation time with and without the cache](part1/generation_time.png)

1. *(1 point)* How the two curves differ, and why the gap grows with the prompt length:

   With the cache (`use_cache=True`) the time is almost flat (1.0–1.8 s for 64 new tokens; the first point, 256 tokens, is slower than the 1024-token one, probably because of GPU warm-up in the first call). Without the cache the time grows roughly linearly with the prompt length (2.35 s at 256 tokens to 15.6 s at 4096 tokens). With the cache, each of the 64 decode steps processes only the one new token and reads the stored keys and values, so the prompt is processed once (prefill). Without it, every decode step recomputes the keys and values of the whole prompt plus the tokens generated so far, so the work per step grows with the prompt length. The speed-up therefore grows from 1.5x to 8.5x.

2. *(1 point)* What the cache costs:

   Memory. The cache stores 2 x N x H_kv x d_h values per token and grows linearly with the context length (for example 112 MiB for Llama-3.2-3B at 1024 tokens, see 1.3b). It also has to be read from GPU memory at every decode step, which makes decoding memory-bandwidth bound, and it limits the context length and the batch size that fit on the GPU.

3. *(1 point)* Why the queries of previous tokens are not cached:

   The query of a token is only used to compute that token's own attention output, when that token is processed. Later tokens attend to earlier tokens through their keys and values, never through their queries. The new token brings its own query, so the old queries are never needed again.

### Question 1.3a (2 points)

| Model | Variant | Reason |
|---|---|---|
| Llama-3.2-3B | GQA | 24 query heads share 8 KV heads (1 < H_kv < H_q); cached keys have shape (1, 8, 1024, 128) |
| Gemma-2B | MQA | 8 query heads but only 1 KV head; cached keys have shape (1, 1, 1024, 256) |
| SmolLM2-1.7B | MHA | 32 query heads and 32 KV heads (H_kv = H_q); cached keys have shape (1, 32, 1024, 64) |
| Llama-3.2-1B | GQA | 32 query heads share 8 KV heads; cached keys have shape (1, 8, 1024, 64) |

### Question 1.3b (3 points)

| Model | Your computation (MiB) | Measured (MiB) | Match? |
|---|---|---|---|
| Llama-3.2-3B | 112.0 | 112.0 | yes |
| Gemma-2B | 18.0 | 18.0 | yes |
| SmolLM2-1.7B | 192.0 | 192.0 | yes |
| Llama-3.2-1B | 32.0 | 32.0 | yes |

Your computation for each model (the numbers you plugged into the formula), size = 2 x N x H_kv x d_h x L x b x p with L = 1024, b = 1, p = 2 bytes:

- Llama-3.2-3B: 2 x 28 x 8 x 128 x 1024 x 2 = 117,440,512 B = 112.0 MiB
- Gemma-2B: 2 x 18 x 1 x 256 x 1024 x 2 = 18,874,368 B = 18.0 MiB
- SmolLM2-1.7B: 2 x 24 x 32 x 64 x 1024 x 2 = 201,326,592 B = 192.0 MiB
- Llama-3.2-1B: 2 x 16 x 8 x 64 x 1024 x 2 = 33,554,432 B = 32.0 MiB

### Question 1.3c (2 points)

![KV cache size versus sequence length](part1/kv_cache_size.png)

1. *(1 point)* What the slope of each line represents:

   The KV cache size is linear in the sequence length L, so the slope is the cache size per token, 2 x N x H_kv x d_h x p bytes: 112 KiB per token for Llama-3.2-3B, 18 KiB for Gemma-2B, 192 KiB for SmolLM2-1.7B and 32 KiB for Llama-3.2-1B.

2. *(1 point)* Why SmolLM2's KV cache is about 6 times larger than Llama-3.2-1B's:

   SmolLM2-1.7B uses MHA with 32 KV heads while Llama-3.2-1B uses GQA with 8 KV heads (4x more), and it has 24 layers instead of 16 (1.5x more); the head dimension is the same (64). 4 x 1.5 = 6, which matches 192 MiB / 32 MiB.

---

## Part 2: KV Cache Compression with kvpress

### Question 2.2 (3 points)

Table printed by `python part2/compare_presses.py`:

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

Which settings failed, and why that fits how each press chooses the tokens it keeps:

Failures: SnapKV at 0.5 (answers `5832`, a wrong identifier), SnapKV at 0.8, and StreamingLLM at 0.8.

- **SnapKV** scores context tokens by the attention they receive from the last 64 context tokens, and the question is not known during compression. The window sits at the end of the logbook, so it attends to what is relevant for the end of the text, not to the station identifier in the middle. At 0.5 the tokens of the identifier are only partly kept (the model gets the digits almost right but changes the last one), at 0.8 they are gone and the model says it does not know.
- **StreamingLLM** keeps the first 4 tokens and the most recent ones, regardless of content. The fact is in the middle of the logbook (the default position): at 0.5 the kept recent half still reaches back to it, at 0.8 only the last 20% of the context is kept and the fact is evicted, so the model has nothing to answer from.
- **Knorm** keeps the keys with the smallest norms, independently of the position and of the question, and it kept the identifier at both ratios on this example. This is a single example, so it shows that the rule does not depend on position, not that it is reliable (see the RULER results in 2.5, where Knorm loses on QA).

### 2.4 Measure the cache size (5 points)

Table printed by `python part2/measure_cache.py` (`formula_MiB` must equal `measured_MiB` in every row):

```text
                     press    L  L_kept  formula_MiB  measured_MiB  kept_fraction  saving
                full cache 1483    1483     162.2031      162.2031         1.0000  0.0000
       MyKeyDiffPress(0.5) 1483     741      81.0469       81.0469         0.4997  0.5003
KeepFirstLastPress(4, 252) 1483     256      28.0000       28.0000         0.1726  0.8274
```

### Question 2.5 (7 points)

1. *(3 points)* Table printed by `python part2/show_results.py` after your `my_keydiff` and `my_snapkv` runs at `compression_ratio=0.5`:

```text
RULER 4K, 64 examples (string match, %)
               no_press (0.00)  knorm (0.50)  my_keydiff (0.50)  my_snapkv (0.50)
fwe                      93.75         87.50              85.42             87.50
niah_single_2           100.00         68.75             100.00             50.00
qa_1                     87.50         50.00              75.00             87.50
vt                       87.50         85.00              85.00             21.25
average                  92.19         72.81              86.36             61.56
```

2. *(4 points)* Your two presses compared with the full cache and `knorm`, task by task: which press loses the most on which task, and one possible reason:

   Losses relative to the full cache (percentage points):

   | | fwe | niah_single_2 | qa_1 | vt |
   |---|---|---|---|---|
   | knorm | -6.3 | -31.3 | -37.5 | -2.5 |
   | my_keydiff | -8.3 | 0.0 | -12.5 | -2.5 |
   | my_snapkv | -6.3 | -50.0 | 0.0 | -66.3 |

   `my_snapkv` loses the most overall, on **vt** (87.5 to 21.3) and on **niah_single_2** (100 to 50). A possible reason: SnapKV judges importance by the attention of the last 64 context tokens, and at compression time the question is not part of the input. In these tasks the answer depends on a few scattered tokens (the needle, the variable assignments of a chain) that the window does not attend to, so they are evicted; vt is the hardest because every link of the chain must survive. `my_keydiff` keeps niah at 100 because the needle's keys are unusual, so their direction differs from the average key direction and the score `-cos(k, k_bar)` is high, but it loses on **qa_1** (-12.5), where the answer depends on a passage, not on a single odd token. `knorm` loses the most on **qa_1** (-37.5) and on niah (-31.3). On qa_1 `my_snapkv` is the best of the three (87.5, no loss), because the question-related passage is large and the window at the end of the context still attends to the main text. The subset is small (16 examples per task, one example is 6.25 points), so differences of one or two examples are not significant.

### Question 2.6 (8 points)

1. *(2 points)* Table printed by `python part2/show_results.py` with your four runs:

```text
RULER 4K, 64 examples (string match, %)
               no_press (0.00)  knorm (0.50)  my_keydiff (0.50)  my_snapkv (0.50)  my_keydiff (0.50, aware)  my_snapkv (0.50, aware)
fwe                      93.75         87.50              85.42             87.50                     81.25                    87.50
niah_single_2           100.00         68.75             100.00             50.00                    100.00                   100.00
qa_1                     87.50         50.00              75.00             87.50                     81.25                    87.50
vt                       87.50         85.00              85.00             21.25                     83.75                    63.75
average                  92.19         72.81              86.36             61.56                     86.56                    84.69
```

2. *(3 points)* Which press gains more from seeing the question, and why, from how each press scores the tokens:

   `my_snapkv` gains much more: the average goes from 61.56 to 84.69 (+23.1), with niah from 50 to 100 and vt from 21.25 to 63.75. `my_keydiff` goes from 86.36 to 86.56 (+0.2). SnapKV's score is the attention that the window queries pay to the context. When the question is appended, it is inside the window, so the score measures how much each context token matters *for the question*, which is exactly what the answer needs. KeyDiff's score only depends on the keys, through the cosine between each key and the mean key direction. No query enters the score, so the question changes nothing about which context tokens are judged important; it only adds the question tokens to the cache.

3. *(3 points)* A realistic use in which the question is not known when the context is compressed, and what would go wrong there with a question-aware cache:

   A chat assistant over an uploaded long document (a contract, a codebase or a paper) or a RAG system with a cached document prefix: the document is prefilled and cached once, and many different questions are asked about it afterwards, one after the other. If the cache was compressed while seeing the first question, it keeps what is relevant to that question and evicts the rest. For the second question the relevant passages may be gone, so the model answers wrongly or says that it does not know, and the cache would have to be rebuilt from the full document for each new question, which loses the benefit of caching.

---

## Part 3: Survey of KVTC (KV Cache Transform Coding) (35 points)

**Paper**: KV Cache Transform Coding for Compact Storage in LLM Inference, Konrad Staniszewski and Adrian Łańcucki (NVIDIA, University of Warsaw), ICLR 2026

**Link**: https://arxiv.org/pdf/2511.01815

**Type**: combination of low-rank projection (PCA), quantization and lossless entropy coding, aimed at storing / offloading the cache between inference phases (called kvtc below)

### 3.2 Summary

#### 3.2.1 Why this paper

I found it by asking Gemini (an AI search assistant) for a recent KV cache compression paper from a top conference; it recommended this ICLR 2026 paper. I then read the full paper myself, and the numbers below are taken from its tables. I chose to keep it because it attacks a different problem from Part 2: not which tokens to evict inside the GPU, but how to store a cache compactly between conversation turns. It also combines two techniques from the lectures (low-rank projection and quantization) with a classic codec idea, so I can compare it with both KIVI and the eviction presses of Part 2.

#### 3.2.2 Where the saving comes from

It reduces the bits per stored value (p) and the effective feature dimension (d_h): trailing PCA components get 0 bits, and a lossless DEFLATE pass adds about 1.23x on average (Section 4.1). The number of tokens L is not reduced; only the 4 first (sink) and the last 128 tokens are kept uncompressed (Section 2). The cache is compressed between inference phases, and "during decoding, the model operates on decompressed KV caches" (Section 3), so it saves GPU memory or transfer bandwidth for *stored* caches, not the working memory during attention. In the main setting (Llama 3.1 8B, kvtc16x) the real compression is 18-22x relative to 16 bit (Table 2).

#### 3.2.3 Method

Calibration (once per model and target ratio): the key (and value) caches of a calibration set are collected, the rotary embedding is undone, and the keys of all l layers and h heads at a token position are concatenated into a row of C in R^(n x p), p = l h d_head. The PCA basis comes from SVD(C - mu) = U S V^T, and X is decorrelated as D = (X - mu) V, reconstructed as X ~ D V^T + mu (Eqs. 2-3). Each principal component i gets a bit width q_i, found by dynamic programming that minimizes ||D - D_q||_F^2 under a bit budget (Eqs. 4-5; Frobenius norm is preserved by the orthonormal V). Groups of {1, 16, 64, 256, 1024} neighbouring components share a 16-bit shift and scale, and many trailing components get 0 bits (Figure 6). The quantized symbols are packed and compressed with DEFLATE on the GPU (nvCOMP). Decompression reverses the steps. The motivating observation is that, after an orthogonal alignment, key heads are very similar (Figure 3), so the whole cache has low-rank structure that a single basis can capture.

#### 3.2.4 Assumptions

- Query-agnostic: it never sees the question; it compresses the cache of whatever text was processed.
- Needs calibration data (about 200K tokens, a 1:1 mix of 1-8K and 8-32K token documents) but no training of the model and no change to its weights or attention; the 10-minute calibration is reported for a 12B model on an H100 (Section 3, Section 5).
- Needs the stored PCA matrices of the model, 2.4% to 8.7% of its parameters (Table 21, Appendix B.14), and a GPU codec path (nvCOMP DEFLATE). It needs no new attention kernel, because attention runs on the decompressed cache.

#### 3.2.5 Experiments and fairness

Models: Llama 3.1 8B, MN-Minitron 8B, Mistral NeMo 12B (Table 2), R1-distilled Qwen 2.5 1.5B/7B (Table 3), Llama 3.3 70B (Table 4). Benchmarks: GSM8K, MMLU, Qasper, LITM, RULER-VT, AIME24/25, LiveCodeBench, MATH-500, NIAH. Baselines: GEAR, KIVI, FP8, H2O, TOVA, xKV and DMS. Main result (Llama 3.1 8B, Table 2): kvtc16x at 18-22x compression gets GSM8K 56.9, MMLU 60.1, Qasper 40.7, LITM 99.3 and RULER-VT 99.1 versus vanilla 56.8, 60.5, 40.4, 99.4 and 99.8, all within 1 point; KIVI-2bit (5x) gets LITM 88.8 and H2O (8x) gets LITM 20.2.

Fairness: the comparison is mostly fair and, if anything, conservative for kvtc: all methods run on the same models in the same simulated multi-turn protocol, and kvtc is compared at a *higher* ratio than GEAR and KIVI (5x) and H2O/TOVA (8x) [Own, from the CR row of Table 2]. Weak points [Own]: the ratio is computed only over the compressed tokens, not counting the 128-token window (Section 4) or the PCA matrices; xKV compresses only the prefill and is compared on that basis; H2O and TOVA were designed for online decoding, not for storage, so they are not the natural competitor. Most results are one setting per benchmark with no query-aware / query-agnostic distinction (all are query-agnostic).

#### 3.2.6 Comparison with methods from the course

- C1 [Authors]: against KIVI and KVQuant (Section 6): they quantize in the original key/value space (per channel for keys, per token for values); kvtc applies a KIVI-style uniform quantizer after the PCA transform, with DP bit allocation. In Table 2, KIVI-2bit (5x) loses 10.6 points on LITM (88.8 vs 99.4) where kvtc16x (18-22x) loses 0.1.
- C2 [Own]: against my `MySnapKVPress` / `MyKeyDiffPress` (Part 2): they evict tokens (reduce L) inside the GPU during prefill and shrink the working memory and the attention cost at decode time; kvtc keeps all tokens and decodes on the decompressed cache. For a single long prompt that must fit in GPU memory, eviction is the tool; for caches that wait for the next turn, kvtc is. SnapKV is query-aware only if the question is in its window, kvtc never is.
- C3 [Authors]: the authors say that kvtc does not change the cache structure and is directly compatible with token eviction (Section 5), so the two could be stacked.

#### 3.2.7 Strengths and weaknesses

- S1 [Authors]: keeps accuracy within 1 point of vanilla at about 20x (Table 2, three 8-12B models), and a 16x cache cuts time-to-first-token up to 8x compared with recomputation (Table 5: 380 ms against 3098 ms, batch 8, 8K context, Mistral NeMo 12B on an H100).
- S2 [Own]: the PCA basis and bit allocation are fitted once per model, with no per-prompt SVD (unlike xKV, per the paper's introduction) and no change to the model, so it is easy to put behind a cache store.
- W1 [Authors]: not an online decoding method; compression takes 379 ms and decompression 267 ms at batch 8 and 8K context (Table 5), and in the vLLM test only the host-memory copy is compressed, not the GPU HBM copy, because that is "more involved" (Appendix B.16).
- W2 [Own]: the overhead is a real cost when memory is not the bottleneck: with 10 concurrent vLLM clients kvtc16x makes the response slower than vanilla (24.2 s vs 21.4 s, TTFT 4.5 s vs 3.4 s; Table 22) and only pays off from 12 clients, when the vanilla cache no longer fits (155.7 s vs 27.9 s).
- W3 [Own]: the PCA matrices cost 8.7% of the parameters of Llama 3.1 8B (328M, Table 21), and the calibration is per model and per target ratio, so serving many models multiplies this storage; I did not find this cost included in the reported compression ratios. The paper's only vLLM evidence is the simplified LMCache experiment of Appendix B.16, so I can not say from the paper that vLLM or SGLang support it in general.

#### 3.2.8 Your rating

4 / 5. A clear, well-evaluated idea with strong results on three model families and a useful, honest latency analysis, and it solves a real serving problem (cache retention and transfer). I take one point off because it does not reduce the working memory during decoding, the overhead hurts when memory is plentiful (Table 22), and the evidence for integration in real serving frameworks is a simplified experiment.

### References

1. K. Staniszewski and A. Łańcucki. KV Cache Transform Coding for Compact Storage in LLM Inference. ICLR 2026. https://arxiv.org/abs/2511.01815
