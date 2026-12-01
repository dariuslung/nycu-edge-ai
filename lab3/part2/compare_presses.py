"""
Part 2.2: compare existing kvpress presses on the logbook example.

    CUDA_VISIBLE_DEVICES=0 python part2/compare_presses.py
    CUDA_VISIBLE_DEVICES=0 python part2/compare_presses.py --ratios 0.5 0.8 0.9 --position end
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ANSWER, ask, context_ids_of, load_pipeline, make_document, print_gpu
from kvpress import KnormPress, SnapKVPress, StreamingLLMPress


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.5, 0.8], help="compression ratios to try")
    parser.add_argument("--position", choices=["beginning", "middle", "end"], default="middle",
                        help="where the fact is in the logbook")
    args = parser.parse_args()

    print_gpu()
    pipe = load_pipeline()
    doc = make_document(args.position)
    print(doc[:300], "...")
    print("context tokens (including chat template):", context_ids_of(pipe, doc).shape[1], "\n")

    rows = [dict(press="full cache", compression_ratio=0.0, answer=ask(pipe, doc, None))]
    for ratio in args.ratios:
        for press in [KnormPress(ratio), SnapKVPress(ratio), StreamingLLMPress(ratio)]:
            rows.append(dict(press=type(press).__name__, compression_ratio=ratio, answer=ask(pipe, doc, press)))
    table = pd.DataFrame(rows)
    table["kept"] = (1 - table.compression_ratio).map("{:.0%}".format)
    table["correct"] = table.answer.str.contains(ANSWER, regex=False)
    with pd.option_context("display.max_colwidth", None, "display.width", 200):
        print(table[["press", "compression_ratio", "kept", "answer", "correct"]].to_string(index=False))


if __name__ == "__main__":
    main()
