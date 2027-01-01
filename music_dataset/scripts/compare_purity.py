import argparse
import re
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        default="artifacts_lastfm"
    )

    parser.add_argument(
        "--out",
        default="artifacts_lastfm/purity_comparison.csv"
    )

    args = parser.parse_args()
    rows = []

    for path in sorted(
        Path(args.input_dir).glob("interpretability_k*_w*.csv")
    ):
        match = re.fullmatch(
            r"interpretability_k(\d+)_w(\d+)\.csv",
            path.name
        )

        if not match:
            continue

        k, width = map(int, match.groups())
        df = pd.read_csv(path)

        for representation in ["SAE", "RawEmbedding"]:

            purity = df.loc[
                df["representation"] == representation,
                "purity_at_k"
            ].dropna()

            if purity.empty:
                continue

            n = len(purity)
            top_n = max(1, (n + 9) // 10)

            rows.append({
                "k": k,
                "width": width,
                "representation": representation,
                "n_features": n,
                "mean_purity": purity.mean(),
                "median_purity": purity.median(),
                "std_purity": purity.std(),
                "max_purity": purity.max(),
                "top_10pct_mean_purity":
                    purity.nlargest(top_n).mean(),
                "count_purity_ge_05":
                    int((purity >= 0.5).sum()),
                "count_purity_ge_07":
                    int((purity >= 0.7).sum()),
                "count_purity_ge_09":
                    int((purity >= 0.9).sum()),
                "fraction_purity_ge_05":
                    (purity >= 0.5).mean(),
                "fraction_purity_ge_07":
                    (purity >= 0.7).mean(),
                "fraction_purity_ge_09":
                    (purity >= 0.9).mean(),
            })

    if not rows:
        raise RuntimeError("No matching interpretability results found.")

    results = pd.DataFrame(rows)

    results = results.sort_values(["k", "width", "representation"])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(out, index=False)

    print(results.round(4).to_string(index=False))
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()