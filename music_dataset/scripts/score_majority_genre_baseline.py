import argparse, csv, json
from pathlib import Path
import pandas as pd
from scripts.llm_io import read_jsonl

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--interpretability", default="artifacts/interpretability_k4_w512.csv")
    ap.add_argument("--eval", default="artifacts/feature_eval_items.jsonl")
    ap.add_argument("--out", default="artifacts/predictions_majority_genre.csv")
    args=ap.parse_args()

    df=pd.read_csv(args.interpretability)
    sae=df[df["representation"]=="SAE"].copy()
    # One row per SAE feature in the starter experiment.
    label_by_feature={
        int(r.feature):str(r.label)
        for r in sae.itertuples(index=False)
    }

    eval_rows={int(r["feature"]):r for r in read_jsonl(args.eval)}
    features=sorted(set(label_by_feature)&set(eval_rows))
    rows=[]
    for feat in features:
        label=label_by_feature[feat]
        for idx,e in enumerate(eval_rows[feat]["examples"]):
            genres=set(str(e["genres"]).split("|"))
            prob=1.0 if label in genres else 0.0
            rows.append({
                "feature":feat,
                "strategy":"majority_genre",
                "model":"deterministic",
                "description":label,
                "item_index_in_prompt":idx,
                "item_idx":int(e["item_idx"]),
                "title":e["title"],
                "genres":e["genres"],
                "probability":prob,
                "is_active":int(e["is_active"]),
                "activation":float(e["activation"]),
            })

    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Saved {len(rows)} rows for {len(features)} features to {out}")

if __name__=="__main__":
    main()
