import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from tqdm import tqdm

from src.interpret import genre_matrix, split_items, infer_majority_label, evaluate_label, pmi_binary

def add_representation(name, S, signs, items, G, genres, desc_idx, eval_idx, topk, require_positive_support=False):
    rows = []
    for j in tqdm(range(S.shape[1]), desc=name):
        for sign_name, sign in signs:
            scores = sign * S[:,j]
            if require_positive_support:
                # For nonnegative SAE latents, do not interpret dead/rare features
                # whose "top-K" set would contain zero activations.
                if (scores[desc_idx] > 0).sum() < topk or (scores[eval_idx] > 0).sum() < topk:
                    continue
            label_idx, top_desc = infer_majority_label(scores,G,desc_idx,topk)
            metrics = evaluate_label(scores,G,label_idx,eval_idx,topk)
            metrics["pmi"] = pmi_binary(scores,G,label_idx,eval_idx,topk)
            rows.append({
                "representation": name,
                "feature": j,
                "direction": sign_name,
                "label": genres[label_idx],
                **metrics
            })
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recommender", default="artifacts/lightgcn.pt")
    ap.add_argument("--sae", default="artifacts/sae_k8_w512.pt")
    ap.add_argument("--items", default="data/processed/items.csv")
    ap.add_argument("--out", default="artifacts/interpretability_results.csv")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--pca-components", type=int, default=64)
    ap.add_argument("--random-components", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rec = torch.load(args.recommender, map_location="cpu")
    sae = torch.load(args.sae, map_location="cpu")
    X = rec["item_embeddings"].numpy()
    Z = sae["activations"].numpy()

    items = pd.read_csv(args.items).sort_values("item_idx").reset_index(drop=True)
    assert len(items) == X.shape[0], "items.csv and embedding matrix disagree"
    genres,G = genre_matrix(items)
    desc_idx, eval_idx = split_items(len(items), seed=args.seed, description_fraction=0.5)

    rows = []
    # SAE TopK/ReLU features: nonnegative, so only positive direction.
    rows += add_representation("SAE", Z, [("+",1.0)], items,G,genres,desc_idx,eval_idx,args.topk, require_positive_support=True)

    # Raw embedding dimensions: test both ends of each axis.
    rows += add_representation("RawEmbedding", X, [("+",1.0),("-", -1.0)], items,G,genres,desc_idx,eval_idx,args.topk)

    ncomp = min(args.pca_components, X.shape[1])
    pca = PCA(n_components=ncomp, random_state=args.seed)
    P = pca.fit_transform(X)
    rows += add_representation("PCA", P, [("+",1.0),("-", -1.0)], items,G,genres,desc_idx,eval_idx,args.topk)

    rng = np.random.default_rng(args.seed)
    R = rng.normal(size=(X.shape[1], args.random_components))
    R /= np.linalg.norm(R, axis=0, keepdims=True) + 1e-12
    Q = X @ R
    rows += add_representation("RandomDirection", Q, [("+",1.0),("-", -1.0)], items,G,genres,desc_idx,eval_idx,args.topk)

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out,index=False)
    print("\nMean metrics by representation:")
    print(out.groupby("representation")[["purity_at_k","average_precision","auroc","f1_at_k_detection","pmi"]].mean().round(4))
    print("\nMedian metrics by representation:")
    print(out.groupby("representation")[["purity_at_k","average_precision","auroc","f1_at_k_detection","pmi"]].median().round(4))
    print("Saved", args.out)

if __name__ == "__main__":
    main()
