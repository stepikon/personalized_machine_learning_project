import argparse
import pandas as pd
import torch
from src.recsys_utils import ranking_metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recommender", default="artifacts/lightgcn.pt")
    ap.add_argument("--sae", default="artifacts/sae_k8_w512.pt")
    ap.add_argument("--data", default="data/processed/interactions.csv")
    ap.add_argument("--k", type=int, default=20)
    args = ap.parse_args()

    rec = torch.load(args.recommender, map_location="cpu")
    sae = torch.load(args.sae, map_location="cpu")
    df = pd.read_csv(args.data)

    U = rec["user_embeddings"].float()
    I = rec["item_embeddings"].float()
    Ih = sae["reconstructed_item_embeddings"].float()

    print("Original:", ranking_metrics(U,I,df,"test",args.k))
    print("SAE reconstruction:", ranking_metrics(U,Ih,df,"test",args.k))
    print("Embedding MSE:", sae["reconstruction_mse"])
    print("Embedding cosine:", sae["reconstruction_cosine"])

if __name__ == "__main__":
    main()
