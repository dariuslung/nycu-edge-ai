"""
Run kvpress's evaluation (evaluation/evaluate.py) on the fixed Part 2 RULER subset.

Provided by the TAs. It reuses kvpress's own EvaluationRunner and changes only two things:
  1. it registers the presses from my_presses.py in PRESS_REGISTRY, so they can be selected by name;
  2. it loads the fixed subset in data/ruler_4k_subset.json instead of sampling the full dataset.

From the lab root:
    CUDA_VISIBLE_DEVICES=0 python part2/run_ruler.py --press_name my_keydiff --compression_ratio 0.5
    CUDA_VISIBLE_DEVICES=0 python part2/run_ruler.py --press_name my_snapkv --compression_ratio 0.5
    CUDA_VISIBLE_DEVICES=0 python part2/run_ruler.py --press_name my_snapkv --compression_ratio 0.5 --query_aware
    CUDA_VISIBLE_DEVICES=0 python part2/run_ruler.py --press_name no_press          # full cache
    CUDA_VISIBLE_DEVICES=0 python part2/run_ruler.py --press_name knorm --compression_ratio 0.5

Any other EvaluationConfig field can be overridden the same way (e.g. --output_dir, --query_aware).
Results go to <output_dir>/<run name>/{predictions.csv, metrics.json, config.yaml}.
"""

import sys
from pathlib import Path

import kvpress
import pandas as pd
from fire import Fire

PART2_DIR = Path(__file__).resolve().parent
# kvpress's evaluation code is not part of the pip package: it lives next to the package in a clone of the repo
EVALUATION_DIR = Path(kvpress.__file__).resolve().parents[1] / "evaluation"
if not (EVALUATION_DIR / "evaluate.py").exists():
    sys.exit(f"Cannot find kvpress's evaluation code at {EVALUATION_DIR}. "
             "Run the lab scripts in the environment created by `uv sync` in the lab folder (see the lab spec).")
sys.path.insert(0, str(EVALUATION_DIR))
sys.path.insert(0, str(PART2_DIR))
sys.path.insert(0, str(PART2_DIR.parent))

from evaluate import EvaluationConfig, EvaluationRunner, logger
from evaluate_registry import PRESS_REGISTRY
from common import fix_chat_template_date
from my_presses import MyKeyDiffPress, MySnapKVPress

SUBSET_PATH = PART2_DIR / "data" / "ruler_4k_subset.json"

# 1. Register the student presses. evaluate.py sets `compression_ratio` on the registered instance.
PRESS_REGISTRY["my_keydiff"] = MyKeyDiffPress()
PRESS_REGISTRY["my_snapkv"] = MySnapKVPress()


class SubsetEvaluationRunner(EvaluationRunner):
    def _setup_model_pipeline(self):
        super()._setup_model_pipeline()
        fix_chat_template_date(self.pipeline.tokenizer)  # same prompts on every day (see common.py)

    # 2. Load the fixed subset instead of load_dataset(...).sample(frac=fraction)
    def _load_and_prepare_dataset(self):
        df = pd.read_json(SUBSET_PATH, orient="records")
        logger.info(f"Loaded the fixed Part 2 subset: {len(df)} examples from {SUBSET_PATH}")
        if self.config.query_aware:
            df["context"] = df["context"] + df["question"]
            df["question"] = ""
        self.df = df


def main(
    press_name: str,
    compression_ratio: float = 0.0,
    model: str = "meta-llama/Llama-3.2-3B-Instruct",
    output_dir: str = str(PART2_DIR / "results"),
    query_aware: bool = False,
    **overrides,
):
    # Fire passes `--query_aware false` as the string "false", which is truthy
    for name, value in {"query_aware": query_aware, **overrides}.items():
        if isinstance(value, str) and value.lower() in ("true", "false"):
            raise ValueError(f"--{name} {value}: use --{name} or --no{name} for boolean flags")
    if not isinstance(query_aware, bool):
        raise ValueError(f"--query_aware expects True or False, got {query_aware!r}")

    subset_size = len(pd.read_json(SUBSET_PATH, orient="records"))
    config = EvaluationConfig(
        dataset="ruler",
        data_dir=f"4096-part2-subset-{subset_size}",  # avoid reusing results from a different subset size
        model=model,
        press_name=press_name,
        compression_ratio=compression_ratio,
        output_dir=output_dir,
        query_aware=query_aware,
        model_kwargs={"dtype": "float16", "attn_implementation": "sdpa"},
        **overrides,
    )
    SubsetEvaluationRunner(config).run_evaluation()


if __name__ == "__main__":
    Fire(main)
