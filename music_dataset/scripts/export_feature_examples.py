import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.interpret import split_items

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sae", default="artifacts/sae_k8_w512.pt")
    ap.add_argument("--items", default="data/processed/items.csv")
    ap.add_argument("--out", default="artifacts/feature_examples.jsonl")
    ap.add_argument("--n-features", type=int, default=50)
    ap.add_argument("--examples-per-feature", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--strategy", choices=["top","stratified"], default="top")
    args = ap.parse_args()

    sae = torch.load(args.sae,map_location="cpu")
    Z = sae["activations"].numpy()
    items = pd.read_csv(args.items).sort_values("item_idx").reset_index(drop=True)
    rng = np.random.default_rng(args.seed)

    description_idx, evaluation_idx = split_items(len(items), seed=args.seed, description_fraction=0.5)
    is_description = np.zeros(len(items), dtype=bool)
    is_description[description_idx] = True

    active_count_desc = (Z[description_idx] > 0).sum(0)
    candidate = np.where(active_count_desc >= args.examples_per_feature)[0]
    if len(candidate) > args.n_features:
        candidate = rng.choice(candidate, size=args.n_features, replace=False)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out,"w",encoding="utf-8") as f:
        for j in candidate:
            scores = Z[:,j]
            active = np.where((scores>0) & is_description)[0]

            if args.strategy == "top":
                chosen = active[np.argsort(scores[active])[-args.examples_per_feature:]][::-1]
            else:
                # Four activation quantiles, sampled only from the DESCRIPTION split.
                order = active[np.argsort(scores[active])]
                bins = np.array_split(order, 4)
                per = max(1,args.examples_per_feature//4)
                chosen = []
                for b in bins:
                    if len(b):
                        take = min(per,len(b))
                        chosen.extend(rng.choice(b,size=take,replace=False).tolist())
                chosen = np.array(chosen[:args.examples_per_feature],dtype=int)

            ex = [{
                "item_idx": int(i),
                "title": str(items.iloc[i].title),
                "genres": str(items.iloc[i].genres),
                "activation": float(scores[i]),
            } for i in chosen]
            f.write(json.dumps({
                "feature":int(j),
                "strategy":args.strategy,
                "seed":args.seed,
                "examples":ex
            })+"\n")

    print("Saved",args.out)
    print("All exported examples come only from the deterministic description split.")
    print("The complementary item split is reserved for held-out interpretation evaluation.")

if __name__ == "__main__":
    main()
