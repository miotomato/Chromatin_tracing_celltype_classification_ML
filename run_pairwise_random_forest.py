#!/usr/bin/env python3
"""Run pairwise subclass random forest classification from a sparse edge matrix."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


def prepare_balanced_pairwise_subset(
    sample_metadata: pd.DataFrame,
    subclass_a: str,
    subclass_b: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    pair_df = sample_metadata[sample_metadata["cluster_subclass"].isin([subclass_a, subclass_b])].copy()
    a_df = pair_df[pair_df["cluster_subclass"] == subclass_a].copy()
    b_df = pair_df[pair_df["cluster_subclass"] == subclass_b].copy()
    target_size = min(len(a_df), len(b_df))
    a_selected = a_df.sample(n=target_size, random_state=seed, replace=False)
    b_selected = b_df.sample(n=target_size, random_state=seed, replace=False)
    selected = pd.concat([a_selected, b_selected], ignore_index=True)
    return selected["sample_index"].to_numpy(dtype=int), selected["cluster_subclass"].to_numpy()


def run_pairwise_random_forest(
    matrix: sparse.csr_matrix,
    sample_metadata: pd.DataFrame,
    n_splits: int,
    seed: int,
    n_estimators: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    subclasses = sorted(sample_metadata["cluster_subclass"].dropna().unique())
    valid_subclasses = [
        subclass
        for subclass in subclasses
        if (sample_metadata["cluster_subclass"] == subclass).sum() >= n_splits
    ]
    accuracy_matrix = pd.DataFrame(np.nan, index=valid_subclasses, columns=valid_subclasses, dtype=float)
    results: list[dict[str, object]] = []

    for subclass in valid_subclasses:
        accuracy_matrix.loc[subclass, subclass] = 1.0

    for subclass_a, subclass_b in itertools.combinations(valid_subclasses, 2):
        row_index, y = prepare_balanced_pairwise_subset(sample_metadata, subclass_a, subclass_b, seed)
        x = matrix[row_index]
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=-1)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        scores = cross_val_score(model, x, y, cv=cv, scoring="accuracy", n_jobs=1)
        mean_accuracy = float(scores.mean())

        accuracy_matrix.loc[subclass_a, subclass_b] = mean_accuracy
        accuracy_matrix.loc[subclass_b, subclass_a] = mean_accuracy
        results.append(
            {
                "subclass_a": subclass_a,
                "subclass_b": subclass_b,
                "samples_per_class": len(row_index) // 2,
                "mean_accuracy": mean_accuracy,
                "fold_accuracies": ",".join(f"{score:.4f}" for score in scores),
            }
        )

    return accuracy_matrix.reset_index(names="subclass"), pd.DataFrame(results)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run pairwise subclass random forest classification from a sparse edge matrix."
    )
    parser.add_argument("--edge-matrix", type=Path, required=True, help="Sparse NPZ matrix from build_edge_feature_matrix.py")
    parser.add_argument("--sample-metadata", type=Path, required=True)
    parser.add_argument("--accuracy-output", type=Path, required=True)
    parser.add_argument("--results-output", type=Path, required=True)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--n-estimators", type=int, default=300)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    matrix = sparse.load_npz(args.edge_matrix).tocsr()
    sample_metadata = pd.read_csv(args.sample_metadata, sep="\t", dtype=str).reset_index(names="sample_index")
    accuracy_matrix, results_df = run_pairwise_random_forest(
        matrix=matrix,
        sample_metadata=sample_metadata,
        n_splits=args.n_splits,
        seed=args.seed,
        n_estimators=args.n_estimators,
    )
    args.accuracy_output.parent.mkdir(parents=True, exist_ok=True)
    args.results_output.parent.mkdir(parents=True, exist_ok=True)
    accuracy_matrix.to_csv(args.accuracy_output, sep="\t", index=False)
    results_df.to_csv(args.results_output, sep="\t", index=False)
    print(f"Accuracy matrix: {args.accuracy_output}")
    print(f"Pairwise RF results: {args.results_output}")


if __name__ == "__main__":
    main()
