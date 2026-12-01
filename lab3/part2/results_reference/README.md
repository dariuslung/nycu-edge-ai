# Part 2 RULER references

The lab subset (`data/ruler_4k_subset.json`) contains **64 examples: 16 per task**
(`niah_single_2`, `vt`, `fwe`, `qa_1`), at a nominal length of 4K tokens.

These are the TA runs on the same subset, model (Llama-3.2-3B-Instruct, float16, SDPA) and settings:
full cache (`no_press`) and `knorm` at `compression_ratio=0.5`.
They were copied from `../results_64/` (RTX A6000, 2026-09-27).
