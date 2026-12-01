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

## Part 3: Survey of [short name of the method] (35 points)

(to be written)
