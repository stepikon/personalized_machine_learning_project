import argparse
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="artifacts/interpretability_results.csv")
    ap.add_argument("--metric", default="average_precision")
    ap.add_argument("--n", type=int, default=15)
    args = ap.parse_args()

    df = pd.read_csv(args.results)
    for rep, g in df.groupby("representation"):
        print("\n===", rep, "===")
        cols = ["feature","direction","label",args.metric,"purity_at_k","pmi"]
        print(g.sort_values(args.metric, ascending=False)[cols].head(args.n).to_string(index=False))

if __name__ == "__main__":
    main()
