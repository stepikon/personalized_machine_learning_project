import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score, accuracy_score,
    brier_score_loss
)

def metric_row(g, threshold):
    y=g["is_active"].astype(int).to_numpy()
    p=g["probability"].astype(float).to_numpy()
    pred=(p>=threshold).astype(int)
    return {
        "average_precision":average_precision_score(y,p),
        "auroc":roc_auc_score(y,p) if len(np.unique(y))>1 else np.nan,
        "precision":precision_score(y,pred,zero_division=0),
        "recall":recall_score(y,pred,zero_division=0),
        "f1":f1_score(y,pred,zero_division=0),
        "accuracy":accuracy_score(y,pred),
        "brier":brier_score_loss(y,p),
    }

def bootstrap_diff(a,b,n=10000,seed=42):
    d=np.asarray(a)-np.asarray(b)
    rng=np.random.default_rng(seed)
    means=np.empty(n)
    for i in range(n):
        means[i]=rng.choice(d,size=len(d),replace=True).mean()
    return float(d.mean()), float(np.quantile(means,.025)), float(np.quantile(means,.975))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--predictions", nargs="+", required=True)
    ap.add_argument("--out-dir", default="artifacts/llm_eval")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    args=ap.parse_args()

    df=pd.concat([pd.read_csv(p) for p in args.predictions],ignore_index=True)
    # Detect accidental duplicate strategy-feature-item entries.
    keys=["strategy","feature","item_idx"]
    if df.duplicated(keys).any():
        dup=df[df.duplicated(keys,keep=False)].sort_values(keys)
        raise ValueError(f"Duplicate predictions found:\n{dup[keys].head(20)}")

    rows=[]
    for (strategy,feature),g in df.groupby(["strategy","feature"]):
        rows.append({"strategy":strategy,"feature":int(feature),
                     **metric_row(g,args.threshold)})
    per=pd.DataFrame(rows)

    metrics=["average_precision","auroc","precision","recall","f1","accuracy","brier"]
    summary=per.groupby("strategy")[metrics].agg(["mean","median","std","count"])

    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    per.to_csv(out/"per_feature_metrics.csv",index=False)
    summary.to_csv(out/"summary_metrics.csv")

    # Pairwise comparisons over common features.
    tests=[]
    strategies=sorted(per.strategy.unique())
    for i,a in enumerate(strategies):
        for b in strategies[i+1:]:
            A=per[per.strategy==a].set_index("feature")
            B=per[per.strategy==b].set_index("feature")
            common=sorted(set(A.index)&set(B.index))
            for metric in ["average_precision","auroc","f1","accuracy"]:
                x=A.loc[common,metric].to_numpy(float)
                y=B.loc[common,metric].to_numpy(float)
                diff=x-y
                try:
                    stat,p=wilcoxon(x,y,zero_method="wilcox",alternative="two-sided")
                except ValueError:
                    stat,p=np.nan,1.0
                mean_diff,lo,hi=bootstrap_diff(x,y,seed=args.seed)
                tests.append({
                    "strategy_a":a,"strategy_b":b,"metric":metric,
                    "n_features":len(common),
                    "mean_a":float(np.mean(x)),"mean_b":float(np.mean(y)),
                    "mean_diff_a_minus_b":mean_diff,
                    "bootstrap95_low":lo,"bootstrap95_high":hi,
                    "wilcoxon_stat":stat,"wilcoxon_p":p,
                    "a_wins":int(np.sum(diff>1e-12)),
                    "b_wins":int(np.sum(diff<-1e-12)),
                    "ties":int(np.sum(np.abs(diff)<=1e-12)),
                })
    tests=pd.DataFrame(tests)
    tests.to_csv(out/"paired_tests.csv",index=False)

    print("\nMEAN PER-FEATURE METRICS")
    print(per.groupby("strategy")[metrics].mean().round(4))
    print("\nMEDIAN PER-FEATURE METRICS")
    print(per.groupby("strategy")[metrics].median().round(4))
    print("\nPAIRED TESTS")
    print(tests.round(4).to_string(index=False))
    print("\nSaved to",out)

if __name__=="__main__":
    main()
