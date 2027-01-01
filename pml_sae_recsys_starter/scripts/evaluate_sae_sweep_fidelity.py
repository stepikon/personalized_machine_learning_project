import argparse, glob, re
from pathlib import Path
import pandas as pd
import torch
import torch.nn.functional as F
from src.recsys_utils import ranking_metrics

PAT=re.compile(r"sae_k(\d+)_w(\d+)\.pt$")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--recommender", default="artifacts/lightgcn.pt")
    ap.add_argument("--data", default="data/processed/interactions.csv")
    ap.add_argument("--sae-glob", default="artifacts/sae_k*_w*.pt")
    ap.add_argument("--out", default="artifacts/fidelity_sweep.csv")
    ap.add_argument("--rank-k", type=int, default=20)
    args=ap.parse_args()

    rec=torch.load(args.recommender,map_location="cpu")
    U=rec["user_embeddings"].float()
    I=rec["item_embeddings"].float()
    df=pd.read_csv(args.data)
    original=ranking_metrics(U,I,df,"test",args.rank_k)

    rows=[]
    for path in sorted(glob.glob(args.sae_glob)):
        m=PAT.search(Path(path).name)
        if not m:
            continue
        k,width=map(int,m.groups())
        sae=torch.load(path,map_location="cpu")
        Ih=sae["reconstructed_item_embeddings"].float()
        mse=float(F.mse_loss(Ih,I))
        cos=float(F.cosine_similarity(Ih,I,dim=1).mean())
        metrics=ranking_metrics(U,Ih,df,"test",args.rank_k)
        rows.append({
            "k":k,"width":width,
            "mse":mse,"cosine":cos,
            f"original_recall@{args.rank_k}":original[f"Recall@{args.rank_k}"],
            f"original_ndcg@{args.rank_k}":original[f"NDCG@{args.rank_k}"],
            f"reconstructed_recall@{args.rank_k}":metrics[f"Recall@{args.rank_k}"],
            f"reconstructed_ndcg@{args.rank_k}":metrics[f"NDCG@{args.rank_k}"],
            "recall_retention":metrics[f"Recall@{args.rank_k}"]/(original[f"Recall@{args.rank_k}"]+1e-12),
            "ndcg_retention":metrics[f"NDCG@{args.rank_k}"]/(original[f"NDCG@{args.rank_k}"]+1e-12),
        })
        print(rows[-1])

    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).sort_values(["k","width"]).to_csv(out,index=False)
    print("Saved",out)

if __name__=="__main__":
    main()
