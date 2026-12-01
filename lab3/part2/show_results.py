"""
Part 2.5 and 2.6: show your RULER runs next to the TA references (string match, in percent).
Question-aware runs (--query_aware) are marked "aware".

    python part2/show_results.py

Reads part2/results_reference/ and part2/results/; only runs on the current subset size are shown.
"""

from pathlib import Path

import pandas as pd
import yaml

PART2_DIR = Path(__file__).resolve().parent
N_EXAMPLES = len(pd.read_json(PART2_DIR / "data" / "ruler_4k_subset.json", orient="records"))


def collect(root):
    runs = {}
    for metrics_file in sorted(Path(root).rglob("metrics.json"), key=lambda p: p.stat().st_mtime):
        config = yaml.safe_load((metrics_file.parent / "config.yaml").read_text())
        if config["data_dir"] != f"4096-part2-subset-{N_EXAMPLES}":
            continue  # ignore runs on other subset sizes
        name = f"{config['press_name']} ({config['compression_ratio']:.2f}{', aware' if config['query_aware'] else ''})"
        runs[name] = {task: m["string_match"] for task, m in pd.read_json(metrics_file).items()}
    return pd.DataFrame(runs)


def main():
    reference = collect(PART2_DIR / "results_reference")
    reference = reference[sorted(reference.columns, key=lambda name: (not name.startswith("no_press"), name))]
    yours = collect(PART2_DIR / "results")
    yours.columns = [f"{name} (yours)" if name in reference.columns else name for name in yours.columns]
    table = pd.concat([reference, yours], axis=1)
    table.loc["average"] = table.mean()
    print(f"RULER 4K, {N_EXAMPLES} examples (string match, %)")
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
