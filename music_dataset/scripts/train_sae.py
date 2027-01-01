import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.common import seed_everything, device_from_arg
from src.sae import TopKSAE

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recommender", default="artifacts/lightgcn.pt")
    ap.add_argument("--out", default="artifacts/sae_k8_w512.pt")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = device_from_arg(args.device)
    rec = torch.load(args.recommender, map_location="cpu")
    X = rec["item_embeddings"].float()

    # Standardize coordinates for SAE optimization.
    mean = X.mean(0, keepdim=True)
    std = X.std(0, keepdim=True).clamp_min(1e-6)
    Xn = (X - mean) / std

    # Internal SAE train/validation split; independent of semantic interpretation split.
    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(Xn))
    rng.shuffle(idx)
    n_val = max(1, int(0.1 * len(idx)))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]

    train_loader = DataLoader(
        TensorDataset(Xn[train_idx]), batch_size=args.batch_size,
        shuffle=True, drop_last=False
    )
    model = TopKSAE(X.shape[1], args.width, args.k).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best = None
    best_val = float("inf")
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for (xb,) in train_loader:
            xb = xb.to(device)
            xhat,z = model(xb)
            loss = F.mse_loss(xhat, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        if (epoch+1) % 20 == 0 or epoch == args.epochs-1:
            model.eval()
            with torch.no_grad():
                xv = Xn[val_idx].to(device)
                xh,z = model(xv)
                val = F.mse_loss(xh,xv).item()
                active = (z > 0).float().sum(1).mean().item()
            print(f"epoch={epoch+1} train_mse={np.mean(losses):.6f} val_mse={val:.6f} L0={active:.2f}")
            if val < best_val:
                best_val = val
                best = {k:v.detach().cpu() for k,v in model.state_dict().items()}

    model.load_state_dict(best)
    model.to(device).eval()
    with torch.no_grad():
        Xdev = Xn.to(device)
        Xhatn,Z = model(Xdev)
        Xhat = Xhatn.cpu() * std + mean
        mse = F.mse_loss(Xhat, X).item()
        cos = F.cosine_similarity(Xhat, X, dim=1).mean().item()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best,
        "input_dim": X.shape[1],
        "latent_dim": args.width,
        "k": args.k,
        "mean": mean,
        "std": std,
        "activations": Z.cpu(),
        "reconstructed_item_embeddings": Xhat.cpu(),
        "reconstruction_mse": mse,
        "reconstruction_cosine": cos,
    }, args.out)
    print(f"Saved {args.out}")
    print({"reconstruction_mse": mse, "reconstruction_cosine": cos})

if __name__ == "__main__":
    main()
