from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support

def genre_matrix(items: pd.DataFrame):
    genres = sorted({g for s in items.genres.fillna("") for g in s.split("|") if g and g != "(no genres listed)"})
    G = np.zeros((len(items), len(genres)), dtype=np.int8)
    g2j = {g:j for j,g in enumerate(genres)}
    for r, s in enumerate(items.genres.fillna("")):
        for g in s.split("|"):
            if g in g2j:
                G[r,g2j[g]] = 1
    return genres, G

def split_items(n_items, seed=42, description_fraction=0.5):
    rng = np.random.default_rng(seed)
    idx = np.arange(n_items)
    rng.shuffle(idx)
    n = int(description_fraction * n_items)
    return np.sort(idx[:n]), np.sort(idx[n:])

def infer_majority_label(scores, G, description_idx, topk=20):
    s = scores[description_idx]
    k = min(topk, len(description_idx))
    top_local = np.argpartition(s, -k)[-k:]
    top_idx = description_idx[top_local]
    counts = G[top_idx].sum(0)
    j = int(np.argmax(counts))
    return j, top_idx

def evaluate_label(scores, G, label_idx, eval_idx, topk=20):
    y = G[eval_idx, label_idx].astype(int)
    s = scores[eval_idx].astype(float)
    k = min(topk, len(eval_idx))
    top_local = np.argpartition(s, -k)[-k:]
    purity = float(y[top_local].mean())

    # AP/AUROC evaluate the continuous activation as a predictor of the fixed semantic label.
    ap = float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else float("nan")
    auc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")

    # Detection-style binary metric: strongest K activations are predicted positives.
    pred = np.zeros_like(y)
    pred[top_local] = 1
    p,r,f,_ = precision_recall_fscore_support(y,pred,average="binary",zero_division=0)
    return {
        "purity_at_k": purity,
        "average_precision": ap,
        "auroc": auc,
        "precision_at_k_detection": float(p),
        "recall_at_k_detection": float(r),
        "f1_at_k_detection": float(f),
        "label_support_eval": int(y.sum()),
    }

def pmi_binary(scores, G, label_idx, eval_idx, active_k=20, eps=1e-12):
    s = scores[eval_idx]
    y = G[eval_idx, label_idx].astype(bool)
    k = min(active_k, len(eval_idx))
    active = np.zeros(len(eval_idx), dtype=bool)
    active[np.argpartition(s, -k)[-k:]] = True
    p_a = active.mean()
    p_b = y.mean()
    p_ab = (active & y).mean()
    return float(np.log((p_ab + eps) / (p_a * p_b + eps)))
