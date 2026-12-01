"""
Part 2.3: try your presses from my_presses.py on the logbook example.

    CUDA_VISIBLE_DEVICES=0 python part2/try_my_presses.py

Run the tests first (python -m pytest part2/tests -q); this script only shows the answers. A press that is not
implemented yet is skipped.

MyPyramidKVPress keeps a different number of tokens in every layer: the script also prints how many tokens each
layer keeps after the prefill, and compares the total with MySnapKVPress.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MiB, ask, cache_nbytes, load_pipeline, make_document, prefill, print_gpu
from my_presses import KeepFirstLastPress, MyKeyDiffPress, MyPyramidKVPress, MySnapKVPress


def try_keydiff(pipe, doc):
    for ratio in [0.5, 0.8]:
        print(f"MyKeyDiffPress({ratio}):", ask(pipe, doc, MyKeyDiffPress(ratio)))


def try_keepfirstlast(pipe, doc):
    for position in ["beginning", "middle", "end"]:
        answer = ask(pipe, make_document(position), KeepFirstLastPress(n_first=4, n_last=252))
        print(f"KeepFirstLastPress(4, 252), fact at the {position:9s}:", answer)


def try_snapkv(pipe, doc):
    for ratio in [0.5, 0.8]:
        print(f"MySnapKVPress({ratio}):", ask(pipe, doc, MySnapKVPress(ratio)))


def try_pyramidkv(pipe, doc):
    for ratio in [0.5, 0.8]:
        print(f"MyPyramidKVPress({ratio}):", ask(pipe, doc, MyPyramidKVPress(ratio)))
    L, cache = prefill(pipe, doc, MyPyramidKVPress(0.5))
    lengths = [layer.keys.shape[2] for layer in cache.layers]
    print(f"MyPyramidKVPress(0.5), tokens kept per layer after the prefill of {L} context tokens:")
    for start in range(0, len(lengths), 7):
        print(f"  layers {start:2d}-{min(start + 6, len(lengths) - 1):2d}:", " ".join(f"{n:4d}" for n in lengths[start:start + 7]))
    pyramid_bytes = cache_nbytes(cache)
    _, cache = prefill(pipe, doc, MySnapKVPress(0.5))
    print(f"  total: {sum(lengths)} tokens, {pyramid_bytes / MiB:.4f} MiB;"
          f" MySnapKVPress(0.5): {cache.get_seq_length()} tokens in every layer, {cache_nbytes(cache) / MiB:.4f} MiB")


def main():
    print_gpu()
    pipe = load_pipeline()
    doc = make_document()
    for name, run in [("MyKeyDiffPress", try_keydiff), ("KeepFirstLastPress", try_keepfirstlast),
                      ("MySnapKVPress", try_snapkv), ("MyPyramidKVPress", try_pyramidkv)]:
        try:
            run(pipe, doc)
        except NotImplementedError:
            print(f"{name}: not implemented yet, skipped")
        print()


if __name__ == "__main__":
    main()
