#!/usr/bin/env python3
"""Run pairwise subclass random forest classification from an edge feature matrix."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


META_COLUMNS = {"cell_label", "cluster_subclass", "cluster_class", "neuron_identity"}


def augment_binary_rows(
    class_df: pd.DataFrame,
    target_size: int,
    feature_columns: list[str],
    rng: np.random.Generator,
    flip_probability: float,
) -> pd.DataFrame:
    rows = []
    source = class_df.reset_index(drop=True)
    for _ in range(target_size):
        base = source.iloc[int(rng.integers(0, len(source)))].copy()
        features = base[feature_columns].to_numpy(dtype=int, copy=True)
        flips = rng.random(len(feature_columns)) < flip_probability
        base.loc[feature_columns] = np.where(flips, 1 - features, features)
        rows.append(base)
    return pd.DataFrame(rows)


def prepare_pairwise_dataset(
    edge_matrix: pd.DataFrame,
    subclass_a: str,
    subclass_b: str,
    feature_columns: list[str],
    n_splits: int,
    seed: int,
    allow_augmentation: bool,
    flip_probability: float,
) -> tuple[pd.DataFrame, str]:
    # Keep each subclass pair balanced so accuracy is not dominated by class size.
    pair_df = edge_matrix[edge_matrix["cluster_subclass"].isin([subclass_a, subclass_b])].copy()
    a_df = pair_df[pair_df["cluster_subclass"] == subclass_a].copy()
    b_df = pair_df[pair_df["cluster_subclass"] == subclass_b].copy()
    min_class_size = min(len(a_df), len(b_df))

    if min_class_size >= n_splits:
        target_size = min_class_size
        a_balanced = a_df.sample(n=target_size, random_state=seed, replace=False)
        b_balanced = b_df.sample(n=target_size, random_state=seed, replace=False)
        return pd.concat([a_balanced, b_balanced], ignore_index=True), "real_balanced"

    if not allow_augmentation:
        raise ValueError(
            f"Not enough cells for {n_splits}-fold CV: {subclass_a} has {len(a_df)}, "
            f"{subclass_b} has {len(b_df)}. Use --allow-augmentation only for workflow inspection."
        )

    # This fallback is only for tiny datasets that cannot support the requested number of CV folds.
    rng = np.random.default_rng(seed)
    target_size = max(n_splits, min_class_size)
    a_balanced = augment_binary_rows(a_df, target_size, feature_columns, rng, flip_probability)
    b_balanced = augment_binary_rows(b_df, target_size, feature_columns, rng, flip_probability)
    return pd.concat([a_balanced, b_balanced], ignore_index=True), "augmented_fallback"


def run_pairwise_random_forest(
    edge_matrix: pd.DataFrame,
    n_splits: int,
    seed: int,
    allow_augmentation: bool,
    flip_probability: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_columns = [column for column in edge_matrix.columns if column not in META_COLUMNS]
    subclasses = sorted(edge_matrix["cluster_subclass"].dropna().unique())
    accuracy_matrix = pd.DataFrame(np.nan, index=subclasses, columns=subclasses, dtype=float)
    result_rows: list[dict[str, object]] = []

    for subclass in subclasses:
        accuracy_matrix.loc[subclass, subclass] = 1.0

    for subclass_a, subclass_b in itertools.combinations(subclasses, 2):
        dataset, dataset_mode = prepare_pairwise_dataset(
            edge_matrix=edge_matrix,
            subclass_a=subclass_a,
            subclass_b=subclass_b,
            feature_columns=feature_columns,
            n_splits=n_splits,
            seed=seed,
            allow_augmentation=allow_augmentation,
            flip_probability=flip_probability,
        )
        x = dataset[feature_columns].to_numpy(dtype=int)
        y = dataset["cluster_subclass"].to_numpy()

        model = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
        # Shuffle within stratified folds so the split pattern is reproducible but not order-dependent.
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        scores = cross_val_score(model, x, y, cv=cv, scoring="accuracy", n_jobs=1)
        mean_accuracy = float(scores.mean())

        accuracy_matrix.loc[subclass_a, subclass_b] = mean_accuracy
        accuracy_matrix.loc[subclass_b, subclass_a] = mean_accuracy
        result_rows.append(
            {
                "subclass_a": subclass_a,
                "subclass_b": subclass_b,
                "n_features": len(feature_columns),
                "samples_per_class": len(dataset) // 2,
                "dataset_mode": dataset_mode,
                "mean_accuracy": mean_accuracy,
                "fold_accuracies": ",".join(f"{score:.4f}" for score in scores),
            }
        )

    return accuracy_matrix.reset_index(names="subclass"), pd.DataFrame(result_rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run pairwise subclass random forest classification from an edge feature matrix."
    )
    parser.add_argument("--edge-matrix", type=Path, required=True)
    parser.add_argument("--accuracy-output", type=Path, required=True)
    parser.add_argument("--results-output", type=Path, required=True)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--allow-augmentation", action="store_true")
    parser.add_argument("--flip-probability", type=float, default=0.02)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    edge_matrix = pd.read_csv(args.edge_matrix, sep="\t")
    accuracy_matrix, results_df = run_pairwise_random_forest(
        edge_matrix=edge_matrix,
        n_splits=args.n_splits,
        seed=args.seed,
        allow_augmentation=args.allow_augmentation,
        flip_probability=args.flip_probability,
    )
    args.accuracy_output.parent.mkdir(parents=True, exist_ok=True)
    args.results_output.parent.mkdir(parents=True, exist_ok=True)
    accuracy_matrix.to_csv(args.accuracy_output, sep="\t", index=False)
    results_df.to_csv(args.results_output, sep="\t", index=False)
    print(f"Accuracy matrix: {args.accuracy_output}")
    print(f"Pairwise RF results: {args.results_output}")


if __name__ == "__main__":
    main()
