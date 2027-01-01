import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.interpret import split_items


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sae",
        default="artifacts/sae_k4_w512.pt",
        help="Path to trained SAE checkpoint",
    )

    parser.add_argument(
        "--items",
        default="data/processed_lastfm/items.csv",
        help="Movie metadata file",
    )

    parser.add_argument(
        "--description-file",
        default="artifacts/feature_examples_top.jsonl",
        help=(
            "JSONL file containing the features that were interpreted. "
            "Only the feature IDs are used from this file."
        ),
    )

    parser.add_argument(
        "--out",
        default="artifacts/feature_eval_items.jsonl",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Must match the seed used for the interpretation split.",
    )

    parser.add_argument(
        "--positive-per-feature",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--negative-per-feature",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--positive-strategy",
        choices=["top", "stratified"],
        default="stratified",
    )

    args = parser.parse_args()

    ################################
    # Load SAE activations
    ###################################

    sae = torch.load(args.sae, map_location="cpu")

    # Shape:
    #   number_of_items x number_of_SAE_features
    Z = sae["activations"].numpy()

    ###################################
    # Load item metadata
    #############################################

    items = (pd.read_csv(args.items).sort_values("item_idx").reset_index(drop=True))

    assert len(items) == Z.shape[0], ("Number of items in items.csv does not match SAE activations.")

    ###########################################################
    # Reconstruct the SAME description/evaluation split
    # used by run_interpretability_experiment.py
    #############################################################

    description_idx, evaluation_idx = split_items(len(items), seed=args.seed, description_fraction=0.5)

    evaluation_mask = np.zeros(len(items), dtype=bool)
    evaluation_mask[evaluation_idx] = True

    #############################################################
    # Read feature IDs that were actually interpreted
    #############################################################

    feature_ids = []

    with open(args.description_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            obj = json.loads(line)
            feature_ids.append(int(obj["feature"]))

    feature_ids = sorted(set(feature_ids))

    print(f"Loaded {len(feature_ids)} interpreted features.")

    #############################################################
    # Random generator
    #############################################################

    rng = np.random.default_rng(args.seed)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    ###############################################################
    # Export held-out examples
    ##############################################################3

    with open(args.out, "w", encoding="utf-8") as fout:

        for feature in feature_ids:

            scores = Z[:, feature]

            # Only items from the held-out evaluation split
            eval_scores = scores[evaluation_idx]

            # Actual positive activations
            active_local = np.where(eval_scores > 0)[0]

            if len(active_local) == 0:
                print(f"Skipping feature {feature}: no positive held-out activations.")
                continue

            active_global = evaluation_idx[active_local]

            ################################################
            # Choose held-out positive examples
            ##################################################

            if args.positive_strategy == "top":

                order = active_global[np.argsort(scores[active_global])[::-1]]

                positive_items = order[:args.positive_per_feature]

            else:
                # Stratified sampling over activation strength.
                #
                # Split active held-out items into four quantiles:
                # low, medium-low, medium-high, high.
                #
                # Then sample approximately equally from each.
                order = active_global[np.argsort(scores[active_global])]

                bins = np.array_split(order, 4)

                per_bin = max(1, args.positive_per_feature // 4)

                selected = []

                for b in bins:

                    if len(b) == 0:
                        continue

                    n_take = min(per_bin, len(b))

                    chosen = rng.choice(b, size=n_take, replace=False)

                    selected.extend(chosen.tolist())

                # If we still need more examples, fill from
                # unused active examples.
                selected = list(dict.fromkeys(selected))

                if len(selected) < args.positive_per_feature:

                    remaining = np.setdiff1d(active_global, np.array(selected, dtype=int))

                    n_extra = min(args.positive_per_feature - len(selected), len(remaining))

                    if n_extra > 0:
                        extra = rng.choice(remaining, size=n_extra, replace=False)

                        selected.extend(extra.tolist())

                positive_items = np.array(selected[: args.positive_per_feature], dtype=int)

            ###################################################
            # Choose held-out negative examples
            #################################################3

            inactive_global = evaluation_idx[eval_scores == 0]

            if len(inactive_global) < args.negative_per_feature:
                negative_items = inactive_global
            else:
                negative_items = rng.choice(inactive_global, size=args.negative_per_feature, replace=False)

            ##########################################
            # Build examples
            ########################################

            examples = []

            for item_idx in positive_items:

                row = items.iloc[item_idx]

                examples.append(
                    {
                        "item_idx": int(item_idx),
                        "title": str(row["title"]),
                        "genres": str(row["genres"]),
                        "activation": float(scores[item_idx]),
                        "is_active": 1,
                    }
                )

            for item_idx in negative_items:

                row = items.iloc[item_idx]

                examples.append(
                    {
                        "item_idx": int(item_idx),
                        "title": str(row["title"]),
                        "genres": str(row["genres"]),
                        "activation": float(scores[item_idx]),
                        "is_active": 0,
                    }
                )

            # Shuffle so positives/negatives are mixed.
            rng.shuffle(examples)

            output = {
                "feature": int(feature),
                "positive_strategy": args.positive_strategy,
                "n_positive": int(
                    sum(x["is_active"] == 1 for x in examples)
                ),
                "n_negative": int(
                    sum(x["is_active"] == 0 for x in examples)
                ),
                "examples": examples,
            }

            fout.write(json.dumps(output) + "\n")

    print()
    print("Saved:", args.out)
    print("All examples come only from the held-out evaluation split.")


if __name__ == "__main__":
    main()