import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from src.interpret import genre_matrix, split_items

def eval_rep(name,X,G,genres,train_idx,test_idx):
    scaler=StandardScaler()
    Xtr=scaler.fit_transform(X[train_idx])
    Xte=scaler.transform(X[test_idx])
    rows=[]
    for j,g in enumerate(genres):
        ytr=G[train_idx,j]
        yte=G[test_idx,j]
        if len(np.unique(ytr))<2 or len(np.unique(yte))<2:
            continue
        clf=LogisticRegression(
            max_iter=3000,class_weight="balanced",solver="liblinear",random_state=42
        )
        clf.fit(Xtr,ytr)
        p=clf.predict_proba(Xte)[:,1]
        rows.append({
            "representation":name,
            "genre":g,
            "support_train":int(ytr.sum()),
            "support_test":int(yte.sum()),
            "average_precision":float(average_precision_score(yte,p)),
            "auroc":float(roc_auc_score(yte,p)),
        })
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--recommender", default="artifacts/lightgcn.pt")
    ap.add_argument("--sae", default="artifacts/sae_k4_w512.pt")
    ap.add_argument("--items", default="data/processed/items.csv")
    ap.add_argument("--out", default="artifacts/genre_probe.csv")
    ap.add_argument("--seed", type=int, default=42)
    args=ap.parse_args()

    rec=torch.load(args.recommender,map_location="cpu")
    sae=torch.load(args.sae,map_location="cpu")
    X=rec["item_embeddings"].numpy()
    Z=sae["activations"].numpy()
    items=pd.read_csv(args.items).sort_values("item_idx").reset_index(drop=True)
    genres,G=genre_matrix(items)
    train_idx,test_idx=split_items(len(items),seed=args.seed,description_fraction=0.5)

    rows=[]
    rows+=eval_rep("RawEmbedding_full",X,G,genres,train_idx,test_idx)
    rows+=eval_rep("SAE_full",Z,G,genres,train_idx,test_idx)

    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows)
    df.to_csv(out,index=False)
    print(df.groupby("representation")[["average_precision","auroc"]].mean().round(4))
    print("Saved",out)

if __name__=="__main__":
    main()
