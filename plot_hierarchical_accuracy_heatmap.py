#!/usr/bin/env python3
"""Plot a hierarchical clustering heatmap from a subclass accuracy matrix."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = mkdtemp(prefix="matplotlib-")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def plot_hierarchical_accuracy_heatmap(accuracy_path: Path, output_path: Path, title: str) -> None:
    accuracy_df = pd.read_csv(accuracy_path, sep="\t")
    accuracy_matrix = accuracy_df.set_index("subclass")
    accuracy_matrix = accuracy_matrix.loc[accuracy_matrix.index, accuracy_matrix.index].astype(float)
    if accuracy_matrix.empty:
        raise RuntimeError("Accuracy matrix is empty.")

    if len(accuracy_matrix) > 1:
        # Cluster on dissimilarity so subclasses with similar classification behavior stay adjacent.
        distance_matrix = 1.0 - accuracy_matrix
        np.fill_diagonal(distance_matrix.values, 0.0)
        condensed = squareform(distance_matrix.values, checks=False)
        ordered_labels = accuracy_matrix.index[leaves_list(linkage(condensed, method="average"))]
    else:
        ordered_labels = accuracy_matrix.index

    ordered = accuracy_matrix.loc[ordered_labels, ordered_labels]
    plt.figure(figsize=(max(6, 1.1 * len(ordered)), max(5, 1.0 * len(ordered))))
    sns.heatmap(
        ordered,
        cmap="rocket_r",
        vmin=0.0,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        square=True,
        cbar_kws={"label": "Cross-validation accuracy"},
    )
    plt.title(title)
    plt.xlabel("Subclass")
    plt.ylabel("Subclass")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot a hierarchical clustering heatmap from a subclass accuracy matrix."
    )
    parser.add_argument("--accuracy-matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", type=str, default="Hierarchical Clustering of Pairwise RF Accuracy")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot_hierarchical_accuracy_heatmap(args.accuracy_matrix, args.output, args.title)
    print(f"Hierarchical heatmap: {args.output}")


if __name__ == "__main__":
    main()
