#!/usr/bin/env python3
"""Plot pairwise subclass learning curves from an edge feature matrix."""

from __future__ import annotations

import argparse
import itertools
import os
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, learning_curve


if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = mkdtemp(prefix="matplotlib-")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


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
    # Build one balanced two-class dataset for a single subclass-vs-subclass comparison.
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

    # This fallback is only for workflow inspection when real sample counts are too small.
    rng = np.random.default_rng(seed)
    target_size = max(n_splits, min_class_size)
    a_balanced = augment_binary_rows(a_df, target_size, feature_columns, rng, flip_probability)
    b_balanced = augment_binary_rows(b_df, target_size, feature_columns, rng, flip_probability)
    return pd.concat([a_balanced, b_balanced], ignore_index=True), "augmented_fallback"


def plot_pairwise_learning_curves(
    edge_matrix: pd.DataFrame,
    output_dir: Path,
    n_splits: int,
    seed: int,
    allow_augmentation: bool,
    flip_probability: float,
    train_size_grid: np.ndarray,
    title_prefix: str,
) -> pd.DataFrame:
    feature_columns = [column for column in edge_matrix.columns if column not in META_COLUMNS]
    subclasses = sorted(edge_matrix["cluster_subclass"].dropna().unique())
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []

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
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        # learning_curve shows how accuracy changes as the training set size increases.
        train_sizes, train_scores, test_scores = learning_curve(
            estimator=model,
            X=x,
            y=y,
            cv=cv,
            train_sizes=train_size_grid,
            scoring="accuracy",
            n_jobs=1,
            shuffle=True,
            random_state=seed,
        )

        train_mean = train_scores.mean(axis=1)
        train_std = train_scores.std(axis=1)
        test_mean = test_scores.mean(axis=1)
        test_std = test_scores.std(axis=1)

        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        ax.plot(train_sizes, train_mean, marker="o", color="#1f4e79", label="Training accuracy")
        ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, color="#1f4e79", alpha=0.15)
        ax.plot(train_sizes, test_mean, marker="s", color="#b85c38", label="Cross-validation accuracy")
        ax.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, color="#b85c38", alpha=0.18)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Training samples")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"{title_prefix}: {subclass_a} vs {subclass_b}")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output_dir / f"learning_curve_{subclass_a}_vs_{subclass_b}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

        for size, train_acc, test_acc in zip(train_sizes, train_mean, test_mean):
            summary_rows.append(
                {
                    "subclass_a": subclass_a,
                    "subclass_b": subclass_b,
                    "dataset_mode": dataset_mode,
                    "train_size": int(size),
                    "train_accuracy_mean": float(train_acc),
                    "cv_accuracy_mean": float(test_acc),
                }
            )

    return pd.DataFrame(summary_rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot pairwise subclass learning curves from an edge feature matrix."
    )
    parser.add_argument("--edge-matrix", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--allow-augmentation", action="store_true")
    parser.add_argument("--flip-probability", type=float, default=0.02)
    parser.add_argument("--train-size-grid", type=float, nargs="+", default=[0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--title-prefix", type=str, default="Learning Curve")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    edge_matrix = pd.read_csv(args.edge_matrix, sep="\t")
    summary_df = plot_pairwise_learning_curves(
        edge_matrix=edge_matrix,
        output_dir=args.output_dir,
        n_splits=args.n_splits,
        seed=args.seed,
        allow_augmentation=args.allow_augmentation,
        flip_probability=args.flip_probability,
        train_size_grid=np.array(args.train_size_grid),
        title_prefix=args.title_prefix,
    )
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.summary_output, sep="\t", index=False)
    print(f"Learning curve summary: {args.summary_output}")


if __name__ == "__main__":
    main()
