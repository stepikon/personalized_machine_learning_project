import argparse
from pathlib import Path
import pandas as pd

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--predictions", nargs="+", required=True)
    ap.add_argument("--per-feature", default="artifacts/llm_eval/per_feature_metrics.csv")
    ap.add_argument("--out", default="artifacts/llm_eval/qualitative_examples.md")
    ap.add_argument("--n-features", type=int, default=3)
    ap.add_argument("--n-errors", type=int, default=5)
    args=ap.parse_args()

    pred=pd.concat([pd.read_csv(p) for p in args.predictions],ignore_index=True)
    metr=pd.read_csv(args.per_feature)
    chunks=["# Qualitative LLM interpretation examples\n"]

    for strategy in [s for s in ["top","stratified"] if s in set(metr.strategy)]:
        m=metr[metr.strategy==strategy].sort_values("average_precision",ascending=False)
        chosen=pd.concat([m.head(args.n_features),m.tail(args.n_features)]).drop_duplicates("feature")
        chunks.append(f"\n## Strategy: {strategy}\n")
        for r in chosen.itertuples(index=False):
            g=pred[(pred.strategy==strategy)&(pred.feature==r.feature)].copy()
            desc=g.description.iloc[0]
            g["error"]=abs(g.is_active-g.probability)
            fp=g[g.is_active==0].sort_values("probability",ascending=False).head(args.n_errors)
            fn=g[g.is_active==1].sort_values("probability",ascending=True).head(args.n_errors)
            chunks.append(
                f"\n### Feature {int(r.feature)} — AP={r.average_precision:.3f}, F1={r.f1:.3f}\n\n"
                f"**Description:** {desc}\n\n"
                "**Highest-scoring false positives / difficult negatives:**\n"
            )
            for x in fp.itertuples(index=False):
                chunks.append(f"- p={x.probability:.2f} — {x.title} — {x.genres}\n")
            chunks.append("\n**Lowest-scoring positives / false negatives:**\n")
            for x in fn.itertuples(index=False):
                chunks.append(f"- p={x.probability:.2f} — {x.title} — {x.genres}\n")
    Path(args.out).write_text("".join(chunks),encoding="utf-8")
    print("Saved",args.out)

if __name__=="__main__":
    main()
