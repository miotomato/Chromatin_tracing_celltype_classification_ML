#!/usr/bin/env python3
"""Plot selected pairwise learning curves for top-performing L1-logistic comparisons."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import StratifiedKFold, cross_validate


if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = mkdtemp(prefix="matplotlib-")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def sanitize_label(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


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


def choose_downsample_sizes(samples_per_class: int, requested_sizes: list[int], n_splits: int) -> list[int]:
    valid_sizes = sorted({size for size in requested_sizes if n_splits <= size <= samples_per_class})
    if samples_per_class not in valid_sizes:
        valid_sizes.append(samples_per_class)
    return valid_sizes


def load_top_pairs(results_path: Path, top_n: int) -> pd.DataFrame:
    results_df = pd.read_csv(results_path, sep="\t")
    if results_df.empty:
        raise RuntimeError("Pairwise lasso results are empty.")
    return results_df.sort_values("mean_accuracy", ascending=False).head(top_n).reset_index(drop=True)


def build_lasso_model(seed: int, c_value: float, max_iter: int) -> LogisticRegression:
    return LogisticRegression(
        penalty="l1",
        solver="liblinear",
        C=c_value,
        max_iter=max_iter,
        random_state=seed,
    )


def evaluate_pair_learning_curve(
    matrix: sparse.csr_matrix,
    sample_metadata: pd.DataFrame,
    subclass_a: str,
    subclass_b: str,
    seed: int,
    n_splits: int,
    c_value: float,
    max_iter: int,
    downsample_sizes: list[int],
) -> pd.DataFrame:
    row_index, y_full = prepare_balanced_pairwise_subset(sample_metadata, subclass_a, subclass_b, seed)
    x_full = matrix[row_index]
    summary_rows: list[dict[str, object]] = []

    for size in downsample_sizes:
        selected_rows: list[int] = []
        selected_labels: list[str] = []
        for offset, subclass in enumerate([subclass_a, subclass_b]):
            subclass_positions = np.where(y_full == subclass)[0]
            rng = np.random.default_rng(seed + size + offset)
            chosen_positions = np.sort(rng.choice(subclass_positions, size=size, replace=False))
            selected_rows.extend(chosen_positions.tolist())
            selected_labels.extend([subclass] * size)

        x = x_full[selected_rows]
        y = np.array(selected_labels, dtype=object)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        model = build_lasso_model(seed=seed, c_value=c_value, max_iter=max_iter)
        scoring = {
            subclass_a: make_scorer(f1_score, pos_label=subclass_a, average="binary"),
            subclass_b: make_scorer(f1_score, pos_label=subclass_b, average="binary"),
        }
        scores = cross_validate(model, x, y, cv=cv, scoring=scoring, n_jobs=1)
        summary_rows.append(
            {
                "subclass_a": subclass_a,
                "subclass_b": subclass_b,
                "samples_per_class": size,
                f"{subclass_a}_f1_mean": float(scores[f"test_{subclass_a}"].mean()),
                f"{subclass_a}_f1_std": float(scores[f"test_{subclass_a}"].std()),
                f"{subclass_b}_f1_mean": float(scores[f"test_{subclass_b}"].mean()),
                f"{subclass_b}_f1_std": float(scores[f"test_{subclass_b}"].std()),
            }
        )
    return pd.DataFrame(summary_rows)


def plot_pair_curve(pair_curve_df: pd.DataFrame, subclass_a: str, subclass_b: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    x = pair_curve_df["samples_per_class"].to_numpy(dtype=int)
    y_a = pair_curve_df[f"{subclass_a}_f1_mean"].to_numpy(dtype=float)
    y_b = pair_curve_df[f"{subclass_b}_f1_mean"].to_numpy(dtype=float)
    ax.plot(x, y_a, marker="o", color="blue", linewidth=1.6, label=subclass_a)
    ax.plot(x, y_b, marker="o", color="red", linewidth=1.6, label=subclass_b)
    ax.set_xlabel("Downsample size (log scale)")
    ax.set_ylabel("F1 Score")
    ax.set_xscale("log")
    ax.set_title(f"Lasso learning curve: {subclass_a} vs {subclass_b}")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_pairwise_lasso_learning_curves(
    matrix: sparse.csr_matrix,
    sample_metadata: pd.DataFrame,
    results_path: Path,
    output_dir: Path,
    summary_output: Path,
    top_n: int,
    n_splits: int,
    seed: int,
    c_value: float,
    max_iter: int,
    downsample_sizes: list[int],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[pd.DataFrame] = []
    top_pairs_df = load_top_pairs(results_path, top_n=top_n)
    for pair in top_pairs_df.itertuples(index=False):
        valid_sizes = choose_downsample_sizes(int(pair.samples_per_class), downsample_sizes, n_splits)
        pair_curve_df = evaluate_pair_learning_curve(
            matrix=matrix,
            sample_metadata=sample_metadata,
            subclass_a=pair.subclass_a,
            subclass_b=pair.subclass_b,
            seed=seed,
            n_splits=n_splits,
            c_value=c_value,
            max_iter=max_iter,
            downsample_sizes=valid_sizes,
        )
        output_name = f"learning_curve_lasso_{sanitize_label(pair.subclass_a)}_{sanitize_label(pair.subclass_b)}.png"
        plot_pair_curve(pair_curve_df, pair.subclass_a, pair.subclass_b, output_dir / output_name)
        all_rows.append(pair_curve_df)

    summary_output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(all_rows, ignore_index=True).to_csv(summary_output, sep="\t", index=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot learning curves for the top-performing pairwise L1-logistic comparisons."
    )
    parser.add_argument("--edge-matrix", type=Path, required=True)
    parser.add_argument("--sample-metadata", type=Path, required=True)
    parser.add_argument("--pairwise-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--c-value", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--downsample-sizes", type=int, nargs="+", default=[20, 30, 50, 100, 200, 500, 1000])
    return parser


def main() -> None:
    args = build_parser().parse_args()
    matrix = sparse.load_npz(args.edge_matrix).tocsr()
    sample_metadata = pd.read_csv(args.sample_metadata, sep="\t", dtype=str).reset_index(names="sample_index")
    plot_pairwise_lasso_learning_curves(
        matrix=matrix,
        sample_metadata=sample_metadata,
        results_path=args.pairwise_results,
        output_dir=args.output_dir,
        summary_output=args.summary_output,
        top_n=args.top_n,
        n_splits=args.n_splits,
        seed=args.seed,
        c_value=args.c_value,
        max_iter=args.max_iter,
        downsample_sizes=args.downsample_sizes,
    )
    print(f"Learning curve summary: {args.summary_output}")


if __name__ == "__main__":
    main()
