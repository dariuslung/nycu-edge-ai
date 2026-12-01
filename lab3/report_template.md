# Lab 3: KV Cache Compression — Report

- **Name**:
- **Student ID**:
- **GPU** (the one you ran the lab on):

> Keep the headings, fill in every answer, and export this file as `report.pdf` (for example from HackMD or VS Code; in HackMD, upload the two plots of Part 1).

---

## Part 1: KV Cache Basics

### Question 1.1 (3 points)

![Generation time with and without the cache](part1/generation_time.png)

1. *(1 point)* How the two curves differ, and why the gap grows with the prompt length:

2. *(1 point)* What the cache costs:

3. *(1 point)* Why the queries of previous tokens are not cached:

### Question 1.3a (2 points)

| Model | Variant | Reason |
|---|---|---|
| Llama-3.2-3B | | |
| Gemma-2B | | |
| SmolLM2-1.7B | | |
| Llama-3.2-1B | | |

### Question 1.3b (3 points)

| Model | Your computation (MiB) | Measured (MiB) | Match? |
|---|---|---|---|
| Llama-3.2-3B | | | |
| Gemma-2B | | | |
| SmolLM2-1.7B | | | |
| Llama-3.2-1B | | | |

Your computation for each model (the numbers you plugged into the formula):

### Question 1.3c (2 points)

![KV cache size versus sequence length](part1/kv_cache_size.png)

1. *(1 point)* What the slope of each line represents:

2. *(1 point)* Why SmolLM2's KV cache is about 6 times larger than Llama-3.2-1B's:

---

## Part 2: KV Cache Compression with kvpress

### Question 2.2 (3 points)

Table printed by `python part2/compare_presses.py`:

```text
(paste the table here)
```

Which settings failed, and why that fits how each press chooses the tokens it keeps:

### 2.4 Measure the cache size (5 points)

Table printed by `python part2/measure_cache.py` (`formula_MiB` must equal `measured_MiB` in every row):

```text
(paste the table here)
```

### Question 2.5 (7 points)

1. *(3 points)* Table printed by `python part2/show_results.py` after your `my_keydiff` and `my_snapkv` runs at `compression_ratio=0.5`:

```text
(paste the table here)
```

2. *(4 points)* Your two presses compared with the full cache and `knorm`, task by task: which press loses the most on which task, and one possible reason:

### Question 2.6 (8 points)

1. *(2 points)* Table printed by `python part2/show_results.py` with your four runs:

```text
(paste the table here)
```

2. *(3 points)* Which press gains more from seeing the question, and why, from how each press scores the tokens:

3. *(3 points)* A realistic use in which the question is not known when the context is compressed, and what would go wrong there with a question-aware cache:

---

## Part 3: Survey of [short name of the method] (35 points)

> Follow the Part 3 instructions (PDF). At most 3 pages (A4, 11-pt font or larger; references do not count), in English or Chinese. Cover every point below; for every number, give the table or figure of the paper it comes from.

**Paper**: [title], [authors], [venue, year]

**Link**: [URL of the public PDF]

**Type**: [eviction / quantization / low-rank projection / sharing across layers / offloading / combination of …]

### 3.2 Summary

#### 3.2.1 Why this paper

#### 3.2.2 Where the saving comes from

#### 3.2.3 Method

#### 3.2.4 Assumptions

#### 3.2.5 Experiments and fairness

#### 3.2.6 Comparison with methods from the course

- C1 [Authors|Own]: …

#### 3.2.7 Strengths and weaknesses

- S1 [Authors|Own]: …
- W1 [Authors|Own]: …

#### 3.2.8 Your rating

[1–5], [why]

### References

1. [the paper you surveyed]

---

## Submission checklist

```text
Lab3_<student_id>.zip
├── report.pdf
└── part2/
    ├── my_presses.py
    ├── measure_cache.py
    └── results/        the four run folders of 2.5 and 2.6
```

- [ ] `report.pdf` answers every question above.
- [ ] `python -m pytest part2/tests -q` passes on the `my_presses.py` and `measure_cache.py` you submit.
- [ ] `part2/results/` contains the folders of `my_keydiff` and `my_snapkv` at 0.50, with and without `__query_aware`.
