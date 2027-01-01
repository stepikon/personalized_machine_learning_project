import argparse
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", default="artifacts/summary.csv")
    args = ap.parse_args()
    frames=[]
    for p in args.results:
        df=pd.read_csv(p)
        df["source_file"]=Path(p).name
        frames.append(df)
    all_df=pd.concat(frames,ignore_index=True)
    metrics=["purity_at_k","average_precision","auroc","f1_at_k_detection","pmi"]
    summary=all_df.groupby(["source_file","representation"])[metrics].agg(["mean","median","std"])
    summary.to_csv(args.out)
    print(summary.round(4))
    print("Saved",args.out)
if __name__=="__main__":
    main()
