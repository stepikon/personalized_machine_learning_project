import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import trange

from src.common import seed_everything, device_from_arg
from src.lightgcn import LightGCN
from src.recsys_utils import build_train_sets, make_norm_adj, sample_bpr_batch, ranking_metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/interactions.csv")
    ap.add_argument("--out", default="artifacts/lightgcn.pt")
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--steps-per-epoch", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reg", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = device_from_arg(args.device)
    df = pd.read_csv(args.data)
    n_users = int(df.user_idx.max()) + 1
    n_items = int(df.item_idx.max()) + 1

    model = LightGCN(n_users, n_items, args.dim, args.layers).to(device)
    adj = make_norm_adj(df, n_users, n_items, device)
    user_pos = build_train_sets(df)
    rng = np.random.default_rng(args.seed)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_ndcg = -1
    best_state = None
    for epoch in trange(args.epochs, desc="LightGCN"):
        model.train()
        losses = []
        for _ in range(args.steps_per_epoch):
            u,p,n = sample_bpr_batch(user_pos, n_items, args.batch_size, rng)
            u,p,n = u.to(device),p.to(device),n.to(device)
            opt.zero_grad()
            loss = model.bpr_loss(u,p,n,adj,args.reg)
            loss.backward()
            opt.step()
            losses.append(loss.item())

        if (epoch+1) % 5 == 0 or epoch == args.epochs-1:
            model.eval()
            with torch.no_grad():
                U,I = model.propagate(adj)
                m = ranking_metrics(U,I,df,split="val",k=20)
            ndcg = m["NDCG@20"]
            print(f"\nepoch={epoch+1} loss={np.mean(losses):.4f} val={m}")
            if ndcg > best_ndcg:
                best_ndcg = ndcg
                best_state = {k:v.detach().cpu() for k,v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device).eval()
    with torch.no_grad():
        U,I = model.propagate(adj)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "n_users": n_users, "n_items": n_items,
        "dim": args.dim, "layers": args.layers,
        "user_embeddings": U.cpu(),
        "item_embeddings": I.cpu(),
        "val_metrics": ranking_metrics(U,I,df,"val",20),
        "test_metrics": ranking_metrics(U,I,df,"test",20),
    }, args.out)
    print("Saved", args.out)
    print("Test:", ranking_metrics(U,I,df,"test",20))

if __name__ == "__main__":
    main()
