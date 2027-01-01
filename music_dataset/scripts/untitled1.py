from pathlib import Path
import argparse
import re
import pandas as pd


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        default="artifacts",
        help="Directory containing interpretability_k*_w*.csv files",
    )

    parser.add_argument(
        "--out",
        default="artifacts/interpretability_sweep_summary.csv",
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)

    pattern = re.compile(
        r"interpretability_k(\d+)_w(\d+)\.csv"
    )

    rows = []

    for path in sorted(input_dir.glob("interpretability_k*_w*.csv")):

        match = pattern.fullmatch(path.name)

        if match is None:
            continue

        k = int(match.group(1))
        width = int(match.group(2))

        df = pd.read_csv(path)

        for representation, group in df.groupby("representation"):

            rows.append({
                "k": k,
                "width": width,
                "representation": representation,

                "n_features": len(group),

                "mean_purity_at_20":
                    group["purity_at_k"].mean(),

                "mean_average_precision":
                    group["average_precision"].mean(),

                "mean_auroc":
                    group["auroc"].mean(),

                "mean_precision":
                    group["precision_at_k_detection"].mean(),

                "mean_recall":
                    group["recall_at_k_detection"].mean(),

                "mean_f1":
                    group["f1_at_k_detection"].mean(),

                "mean_pmi":
                    group["pmi"].mean(),
            })

    summary = pd.DataFrame(rows)

    summary = summary.sort_values(
        ["k", "width", "representation"]
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    summary.to_csv(out, index=False)

    print(summary.to_string(index=False))
    print()
    print("Saved:", out)


if __name__ == "__main__":
    main()