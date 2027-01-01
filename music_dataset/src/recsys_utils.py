from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from collections import defaultdict

def load_interactions(path="data/processed/interactions.csv"):
    return pd.read_csv(path)

def build_train_sets(df):
    train = df[df.split == "train"]
    user_pos = defaultdict(set)
    for u, i in train[["user_idx","item_idx"]].itertuples(index=False):
        user_pos[int(u)].add(int(i))
    return user_pos

def make_norm_adj(df, n_users, n_items, device):
    train = df[df.split == "train"]
    users = torch.tensor(train.user_idx.to_numpy(), dtype=torch.long)
    items = torch.tensor(train.item_idx.to_numpy(), dtype=torch.long) + n_users
    row = torch.cat([users, items])
    col = torch.cat([items, users])
    deg = torch.bincount(row, minlength=n_users+n_items).float()
    vals = 1.0 / torch.sqrt(deg[row].clamp_min(1) * deg[col].clamp_min(1))
    idx = torch.stack([row, col], dim=0)
    adj = torch.sparse_coo_tensor(idx, vals, (n_users+n_items, n_users+n_items)).coalesce()
    return adj.to(device)

def sample_bpr_batch(user_pos, n_items, batch_size, rng):
    users = rng.choice(list(user_pos.keys()), size=batch_size, replace=True)
    pos = []
    neg = []
    for u in users:
        p = rng.choice(list(user_pos[int(u)]))
        while True:
            n = int(rng.integers(0, n_items))
            if n not in user_pos[int(u)]:
                break
        pos.append(p)
        neg.append(n)
    return (torch.tensor(users, dtype=torch.long), torch.tensor(pos, dtype=torch.long), torch.tensor(neg, dtype=torch.long))

@torch.no_grad()
def ranking_metrics(user_emb, item_emb, df, split="test", k=20, batch_users=512):
    # Exclude training items; evaluate one held-out positive/user for val/test.
    train = df[df.split == "train"]
    seen = defaultdict(set)
    for u, i in train[["user_idx","item_idx"]].itertuples(index=False):
        seen[int(u)].add(int(i))

    targets = dict(
        df[df.split == split][["user_idx","item_idx"]]
        .itertuples(index=False, name=None)
    )
    users = sorted(targets.keys())
    recalls, ndcgs = [], []

    item_emb = item_emb.float()
    for start in range(0, len(users), batch_users):
        us = users[start:start+batch_users]
        uvec = user_emb[torch.tensor(us, device=user_emb.device)].float()
        scores = uvec @ item_emb.T
        for r, u in enumerate(us):
            if seen[u]:
                scores[r, torch.tensor(list(seen[u]), device=scores.device)] = -1e9
        topk = torch.topk(scores, k=min(k, item_emb.shape[0]), dim=1).indices.cpu().numpy()
        for r, u in enumerate(us):
            target = targets[u]
            arr = topk[r]
            hit_pos = np.where(arr == target)[0]
            if len(hit_pos):
                rank = int(hit_pos[0]) + 1
                recalls.append(1.0)
                ndcgs.append(1.0 / np.log2(rank + 1))
            else:
                recalls.append(0.0)
                ndcgs.append(0.0)
    return {"Recall@%d"%k: float(np.mean(recalls)),
            "NDCG@%d"%k: float(np.mean(ndcgs))}
