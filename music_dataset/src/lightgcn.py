from __future__ import annotations
import torch
from torch import nn

class LightGCN(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.dim = dim
        self.n_layers = n_layers
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

    def propagate(self, norm_adj: torch.Tensor):
        x = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        out = [x]
        for _ in range(self.n_layers):
            x = torch.sparse.mm(norm_adj, x)
            out.append(x)
        x_final = torch.stack(out, dim=0).mean(dim=0)
        users = x_final[:self.n_users]
        items = x_final[self.n_users:]
        return users, items

    def bpr_loss(self, users, pos, neg, norm_adj, reg=1e-4):
        u_all, i_all = self.propagate(norm_adj)
        u = u_all[users]
        p = i_all[pos]
        n = i_all[neg]
        pos_scores = (u * p).sum(-1)
        neg_scores = (u * n).sum(-1)
        loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-12).mean()
        reg_loss = (
            self.user_emb(users).pow(2).sum() +
            self.item_emb(pos).pow(2).sum() +
            self.item_emb(neg).pow(2).sum()
        ) / (2.0 * len(users))
        return loss + reg * reg_loss
