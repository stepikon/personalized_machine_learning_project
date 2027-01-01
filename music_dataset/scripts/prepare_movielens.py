from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw/ml-1m")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--min-rating", type=float, default=4.0,
                    help="Treat ratings >= threshold as positive implicit feedback.")
    args = ap.parse_args()

    raw = Path(args.raw_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ratings = pd.read_csv(
        raw / "ratings.dat",
        sep="::", engine="python", header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
        encoding="latin-1",
    )
    movies = pd.read_csv(
        raw / "movies.dat",
        sep="::", engine="python", header=None,
        names=["item_id", "title", "genres"],
        encoding="latin-1",
    )

    ratings = ratings[ratings.rating >= args.min_rating].copy()

    # Map IDs to contiguous indices.
    user_ids = sorted(ratings.user_id.unique())
    item_ids = sorted(ratings.item_id.unique())
    u2idx = {u: i for i, u in enumerate(user_ids)}
    i2idx = {it: i for i, it in enumerate(item_ids)}

    ratings["user_idx"] = ratings.user_id.map(u2idx)
    ratings["item_idx"] = ratings.item_id.map(i2idx)

    # Temporal leave-two-out: last positive test, second-last validation.
    ratings = ratings.sort_values(["user_idx", "timestamp"])
    groups = []
    for u, g in ratings.groupby("user_idx", sort=False):
        if len(g) < 3:
            continue
        g = g.copy()
        g["split"] = "train"
        g.iloc[-2, g.columns.get_loc("split")] = "val"
        g.iloc[-1, g.columns.get_loc("split")] = "test"
        groups.append(g)
    ratings = pd.concat(groups, ignore_index=True)

    # Remove users/items no longer present after filtering small groups.
    active_users = sorted(ratings.user_idx.unique())
    # user_idx is already compact for nearly all cases; remap anyway.
    old_to_new_u = {old: new for new, old in enumerate(active_users)}
    ratings["user_idx"] = ratings.user_idx.map(old_to_new_u)

    active_item_ids = sorted(ratings.item_id.unique())
    i2idx = {it: i for i, it in enumerate(active_item_ids)}
    ratings["item_idx"] = ratings.item_id.map(i2idx)

    meta = movies[movies.item_id.isin(active_item_ids)].copy()
    meta["item_idx"] = meta.item_id.map(i2idx)
    meta = meta.sort_values("item_idx")
    meta["genres"] = meta["genres"].fillna("")
    meta.to_csv(out / "items.csv", index=False)

    ratings[["user_idx","item_idx","timestamp","split"]].to_csv(
        out / "interactions.csv", index=False
    )

    print(f"Users: {ratings.user_idx.nunique():,}")
    print(f"Items: {ratings.item_idx.nunique():,}")
    print(f"Positive interactions: {len(ratings):,}")
    print(ratings.split.value_counts())
    print("Saved:", out)

if __name__ == "__main__":
    main()
