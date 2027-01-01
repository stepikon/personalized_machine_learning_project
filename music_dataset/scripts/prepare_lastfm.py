from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def find_file(root: Path, name: str) -> Path:
    direct = root / name
    if direct.exists():
        return direct
    matches = list(root.rglob(name))
    if not matches:
        raise FileNotFoundError(f"Could not find {name} under {root}")
    return matches[0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw/lastfm-2k")
    ap.add_argument("--out-dir", default="data/processed_lastfm")
    ap.add_argument("--seed", type=int, default=42)

    # Metadata vocabulary controls. Raw Last.fm has ~12k free-form tags,
    # which is too sparse/noisy for the existing majority-label protocol.
    ap.add_argument("--top-tags", type=int, default=50,
                    help="Keep the globally most widely used tags among active artists.")
    ap.add_argument("--max-tags-per-item", type=int, default=5,
                    help="Maximum retained metadata tags per artist.")
    args = ap.parse_args()

    raw = Path(args.raw_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    user_artists_path = find_file(raw, "user_artists.dat")
    artists_path = find_file(raw, "artists.dat")
    tags_path = find_file(raw, "tags.dat")
    user_tags_path = find_file(raw, "user_taggedartists.dat")

    interactions = pd.read_csv(user_artists_path, sep="\t")
    artists = pd.read_csv(artists_path, sep="\t")
    tags = pd.read_csv(tags_path, sep="\t", encoding="latin-1")
    user_tags = pd.read_csv(user_tags_path, sep="\t")

    required_inter = {"userID", "artistID", "weight"}
    if not required_inter.issubset(interactions.columns):
        raise ValueError(f"{user_artists_path} has unexpected columns: {interactions.columns.tolist()}")

    # Every user-artist relation means the artist was listened to, so it is a
    # positive implicit-feedback edge.  We do NOT threshold the play count.
    interactions = interactions[["userID", "artistID", "weight"]].copy()

    # Need one train, one validation, one test interaction at minimum.
    counts = interactions.groupby("userID").size()
    keep_users = counts[counts >= 3].index
    interactions = interactions[interactions.userID.isin(keep_users)].copy()

    # Contiguous IDs, as expected by the existing LightGCN code.
    user_ids = sorted(interactions.userID.unique())
    item_ids = sorted(interactions.artistID.unique())
    u2idx = {u: i for i, u in enumerate(user_ids)}
    i2idx = {it: i for i, it in enumerate(item_ids)}
    interactions["user_idx"] = interactions.userID.map(u2idx)
    interactions["item_idx"] = interactions.artistID.map(i2idx)

    # Last.fm user_artists.dat has listening counts but no listening timestamp.
    # Therefore use deterministic RANDOM leave-two-out per user rather than
    # pretending that weight is chronological.
    rng = np.random.default_rng(args.seed)
    groups = []
    for _, g in interactions.groupby("user_idx", sort=True):
        g = g.copy()
        order = rng.permutation(len(g))
        g["split"] = "train"
        g.iloc[order[-2], g.columns.get_loc("split")] = "val"
        g.iloc[order[-1], g.columns.get_loc("split")] = "test"
        groups.append(g)
    interactions = pd.concat(groups, ignore_index=True)

    # ---------------- Metadata: artist tags ----------------
    # Count each user's assignment of a given tag to an artist only once.
    user_tags = user_tags[["userID", "artistID", "tagID"]].drop_duplicates()
    user_tags = user_tags[user_tags.artistID.isin(item_ids)].copy()

    tag_counts = (
        user_tags.groupby(["artistID", "tagID"])
        .size()
        .rename("n_users")
        .reset_index()
        .merge(tags[["tagID", "tagValue"]], on="tagID", how="left")
    )
    tag_counts["tagValue"] = (
        tag_counts["tagValue"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.replace("|", "/", regex=False)
    )
    tag_counts = tag_counts[tag_counts.tagValue != ""]

    # Pick a manageable global vocabulary based primarily on artist coverage.
    global_stats = (
        tag_counts.groupby(["tagID", "tagValue"])
        .agg(
            artist_coverage=("artistID", "nunique"),
            user_assignments=("n_users", "sum"),
        )
        .reset_index()
        .sort_values(
            ["artist_coverage", "user_assignments", "tagValue"],
            ascending=[False, False, True],
        )
        .head(args.top_tags)
    )
    kept_tag_ids = set(global_stats.tagID.tolist())
    tag_counts = tag_counts[tag_counts.tagID.isin(kept_tag_ids)].copy()

    # For every artist, keep only its strongest few tags.
    tag_counts = tag_counts.merge(
        global_stats[["tagID", "artist_coverage"]],
        on="tagID",
        how="left",
    )
    tag_counts = tag_counts.sort_values(
        ["artistID", "n_users", "artist_coverage", "tagValue"],
        ascending=[True, False, False, True],
    )
    tag_counts = tag_counts.groupby("artistID", sort=False).head(args.max_tags_per_item)

    artist_tag_strings = (
        tag_counts.groupby("artistID")["tagValue"]
        .apply(lambda s: "|".join(dict.fromkeys(s.tolist())))
        .rename("genres")
        .reset_index()
    )

    # Keep the SAME schema the rest of the original project expects:
    # item_id, title, genres, item_idx.
    meta = artists[artists["id"].isin(item_ids)].copy()
    meta = meta.rename(columns={"id": "item_id", "name": "title"})
    meta["item_idx"] = meta.item_id.map(i2idx)
    meta = meta.merge(
        artist_tag_strings.rename(columns={"artistID": "item_id"}),
        on="item_id",
        how="left",
    )
    meta["genres"] = meta["genres"].fillna("")
    meta = meta.sort_values("item_idx")

    meta[["item_id", "title", "genres", "item_idx"]].to_csv(
        out / "items.csv", index=False
    )
    interactions[["user_idx", "item_idx", "weight", "split"]].to_csv(
        out / "interactions.csv", index=False
    )
    global_stats.to_csv(out / "retained_tags.csv", index=False)

    print(f"Users: {interactions.user_idx.nunique():,}")
    print(f"Artists/items: {interactions.item_idx.nunique():,}")
    print(f"Positive interactions: {len(interactions):,}")
    print(interactions.split.value_counts())
    print(f"Retained tag vocabulary: {len(global_stats):,}")
    with_meta = (meta.genres.str.len() > 0).sum()
    print(f"Artists with >=1 retained tag: {with_meta:,} / {len(meta):,}")
    print("Saved:", out)
    print("NOTE: items.csv column 'genres' contains Last.fm TAGS for compatibility.")

if __name__ == "__main__":
    main()
