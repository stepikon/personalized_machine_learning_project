import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def savefig(path):
    plt.tight_layout()
    plt.savefig(path,dpi=200,bbox_inches="tight")
    plt.close()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--interpretability-summary", default="artifacts/sae_sweep_summary.csv")
    ap.add_argument("--llm-per-feature", default="artifacts/llm_eval/per_feature_metrics.csv")
    ap.add_argument("--fidelity", default="artifacts/fidelity_sweep.csv")
    ap.add_argument("--out-dir", default="artifacts/figures")
    args=ap.parse_args()
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)

    # LLM paired AP scatter
    llm=pd.read_csv(args.llm_per_feature)
    if {"top","stratified"}.issubset(set(llm.strategy)):
        a=llm[llm.strategy=="top"].set_index("feature")
        b=llm[llm.strategy=="stratified"].set_index("feature")
        common=sorted(set(a.index)&set(b.index))
        plt.figure(figsize=(5.5,5))
        plt.scatter(a.loc[common,"average_precision"],b.loc[common,"average_precision"],alpha=.8)
        plt.plot([0,1],[0,1],"--",linewidth=1)
        plt.xlabel("Top-only description AP")
        plt.ylabel("Stratified description AP")
        plt.title("Held-out description quality by feature")
        savefig(out/"llm_top_vs_stratified_ap.png")

    # Fidelity: NDCG retention vs sparsity, one line per width.
    fid_path=Path(args.fidelity)
    if fid_path.exists():
        f=pd.read_csv(fid_path)
        plt.figure(figsize=(6,4))
        for width,g in f.groupby("width"):
            g=g.sort_values("k")
            plt.plot(g.k,g.ndcg_retention,marker="o",label=f"width={width}")
        plt.xlabel("Top-K sparsity K")
        plt.ylabel("NDCG@20 retention")
        plt.title("SAE recommendation fidelity")
        plt.legend()
        savefig(out/"fidelity_ndcg_retention.png")
    
    # NEW: Purity@20 vs sparsity
    import glob
    import re
    
    pattern = re.compile(r"interpretability_k(\d+)_w(\d+)\.csv$")
    
    rows = []
    
    for path in glob.glob("artifacts/interpretability_k*_w*.csv"):
        m = pattern.search(Path(path).name)
        if not m:
            continue
    
        k = int(m.group(1))
        width = int(m.group(2))
    
        df = pd.read_csv(path)
    
        sae = df[df["representation"] == "SAE"].copy()
    
        rows.append({
            "k": k,
            "width": width,
            "purity": sae["purity_at_k"].mean(),
        })
    
    purity_df = pd.DataFrame(rows)
    
    if not purity_df.empty:
        plt.figure(figsize=(6, 4))
    
        for width, g in purity_df.groupby("width"):
            g = g.sort_values("k")
    
            plt.plot(
                g["k"],
                g["purity"],
                marker="o",
                label=f"width={width}",
            )

    plt.xlabel("Top-K sparsity K")
    plt.ylabel("Mean Purity@20")
    plt.title("SAE semantic coherence vs sparsity")
    plt.legend()

    savefig(out / "purity_vs_sparsity.png")

    print("Saved figures to",out)

if __name__=="__main__":
    main()
