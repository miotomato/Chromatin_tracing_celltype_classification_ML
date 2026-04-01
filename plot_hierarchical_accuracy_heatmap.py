#!/usr/bin/env python3
"""Plot grouped subclass heatmaps and constrained hierarchical dendrogram heatmaps."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = mkdtemp(prefix="matplotlib-")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.collections as mcollections
import seaborn as sns


GROUP_ORDER = ["Gluta", "GABA", "Glial", "Vascular"]
GROUP_COLORS = {
    "Gluta": "#b7c9e8",
    "GABA": "#8fa7d6",
    "Glial": "#ffe699",
    "Vascular": "#f8cbad",
}
SUBCLASS_GROUPS = {
    "L2/3 IT": "Gluta",
    "L4/5 IT": "Gluta",
    "L5 ET": "Gluta",
    "L5 IT": "Gluta",
    "L5/6 NP": "Gluta",
    "L6 CT": "Gluta",
    "L6 IT": "Gluta",
    "L6b": "Gluta",
    "Lamp5": "GABA",
    "Pvalb": "GABA",
    "Sncg": "GABA",
    "Sst": "GABA",
    "Vip": "GABA",
    "Astro": "Glial",
    "Micro": "Glial",
    "OPC": "Glial",
    "Oligo": "Glial",
    "Endo-PVM": "Vascular",
    "Peri": "Vascular",
    "SMC-VLMC": "Vascular",
}
DISPLAY_LABELS = {
    "Astro": "Astro",
    "Oligo": "Oligo",
    "Micro": "Micro",
    "Peri": "Peri",
    "Endo-PVM": "Endo",
}


def load_accuracy_matrix(accuracy_path: Path) -> pd.DataFrame:
    accuracy_df = pd.read_csv(accuracy_path, sep="\t")
    accuracy_matrix = accuracy_df.set_index("subclass")
    accuracy_matrix = accuracy_matrix.loc[accuracy_matrix.index, accuracy_matrix.index].astype(float)
    if accuracy_matrix.empty:
        raise RuntimeError("Accuracy matrix is empty.")
    return accuracy_matrix


def average_distance(distance_matrix: pd.DataFrame, members_a: list[str], members_b: list[str]) -> float:
    return float(distance_matrix.loc[members_a, members_b].to_numpy(dtype=float).mean())


def local_group_order(labels: list[str], accuracy_matrix: pd.DataFrame) -> list[str]:
    if len(labels) <= 2:
        return labels
    subset = accuracy_matrix.loc[labels, labels]
    distance_matrix = 1.0 - subset
    np.fill_diagonal(distance_matrix.values, 0.0)
    condensed = squareform(distance_matrix.values, checks=False)
    local_linkage = linkage(condensed, method="average", optimal_ordering=True)
    order = sns.matrix.ClusterGrid(subset).dendrogram_row.reordered_ind if False else None
    del order
    from scipy.cluster.hierarchy import leaves_list

    return subset.index[leaves_list(local_linkage)].tolist()


def build_grouped_order(accuracy_matrix: pd.DataFrame) -> list[str]:
    ordered_labels: list[str] = []
    for group in GROUP_ORDER:
        labels = [label for label in accuracy_matrix.index if SUBCLASS_GROUPS.get(label) == group]
        ordered_labels.extend(local_group_order(labels, accuracy_matrix))
    ordered_labels.extend([label for label in accuracy_matrix.index if label not in ordered_labels])
    return ordered_labels


def ordered_constrained_linkage(labels: list[str], distance_matrix: pd.DataFrame) -> np.ndarray | None:
    if len(labels) <= 1:
        return None

    clusters = [{"id": idx, "members": [label], "count": 1} for idx, label in enumerate(labels)]
    next_id = len(labels)
    previous_height = 0.0
    rows: list[list[float]] = []

    while len(clusters) > 1:
        best_idx = None
        best_distance = None
        for idx in range(len(clusters) - 1):
            distance = average_distance(distance_matrix, clusters[idx]["members"], clusters[idx + 1]["members"])
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_idx = idx

        left = clusters[best_idx]
        right = clusters[best_idx + 1]
        height = max(float(best_distance), previous_height + 1e-6)
        rows.append([left["id"], right["id"], height, left["count"] + right["count"]])
        merged = {
            "id": next_id,
            "members": left["members"] + right["members"],
            "count": left["count"] + right["count"],
        }
        clusters = clusters[:best_idx] + [merged] + clusters[best_idx + 2 :]
        next_id += 1
        previous_height = height

    return np.array(rows, dtype=float)


def build_constrained_global_linkage(accuracy_matrix: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    ordered_labels = build_grouped_order(accuracy_matrix)
    distance_matrix = 1.0 - accuracy_matrix.loc[ordered_labels, ordered_labels]
    np.fill_diagonal(distance_matrix.values, 0.0)

    total_leaves = len(ordered_labels)
    next_cluster_id = total_leaves
    rows: list[list[float]] = []
    group_roots: dict[str, dict[str, object]] = {}
    start = 0

    for group in GROUP_ORDER:
        group_labels = [label for label in ordered_labels if SUBCLASS_GROUPS.get(label) == group]
        n = len(group_labels)
        if n == 0:
            continue
        local_linkage = ordered_constrained_linkage(group_labels, distance_matrix)
        if local_linkage is None:
            root_id = start
            root_height = 0.0
        else:
            local_to_global: dict[int, int] = {}
            for row_idx, (left, right, height, count) in enumerate(local_linkage):
                left = int(left)
                right = int(right)
                left_global = start + left if left < n else local_to_global[left]
                right_global = start + right if right < n else local_to_global[right]
                rows.append([left_global, right_global, float(height), float(count)])
                local_to_global[n + row_idx] = next_cluster_id
                root_id = next_cluster_id
                root_height = float(height)
                next_cluster_id += 1
        group_roots[group] = {
            "id": root_id,
            "labels": group_labels,
            "count": n,
            "height": root_height,
        }
        start += n

    def merge_groups(name: str, left_name: str, right_name: str) -> None:
        nonlocal next_cluster_id
        left = group_roots[left_name]
        right = group_roots[right_name]
        height = max(
            average_distance(distance_matrix, left["labels"], right["labels"]),
            float(left["height"]),
            float(right["height"]),
        ) + 1e-3
        count = int(left["count"]) + int(right["count"])
        rows.append([left["id"], right["id"], height, count])
        group_roots[name] = {
            "id": next_cluster_id,
            "labels": left["labels"] + right["labels"],
            "count": count,
            "height": height,
        }
        next_cluster_id += 1

    merge_groups("Neuron", "Gluta", "GABA")
    merge_groups("Non-neuronal", "Glial", "Vascular")
    merge_groups("All", "Neuron", "Non-neuronal")
    return ordered_labels, np.array(rows, dtype=float)


def draw_group_boundaries(ax: plt.Axes, ordered_labels: list[str]) -> None:
    running_total = 0
    for group in GROUP_ORDER[:-1]:
        count = sum(1 for label in ordered_labels if SUBCLASS_GROUPS.get(label) == group)
        running_total += count
        ax.axhline(running_total, color="white", linewidth=1.6)
        ax.axvline(running_total, color="white", linewidth=1.6)


def plot_grouped_accuracy_heatmap(accuracy_path: Path, output_path: Path, title: str) -> None:
    accuracy_matrix = load_accuracy_matrix(accuracy_path)
    ordered_labels = build_grouped_order(accuracy_matrix)
    ordered = accuracy_matrix.loc[ordered_labels, ordered_labels]

    fig, ax = plt.subplots(figsize=(11, 10))
    sns.heatmap(
        ordered,
        cmap="viridis",
        vmin=0.5,
        vmax=0.8,
        linewidths=0.0,
        cbar_kws={"label": "Random forest accuracy value"},
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(title, pad=12)
    draw_group_boundaries(ax, ordered_labels)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_grouped_block_dendrogram_heatmap(accuracy_path: Path, output_path: Path, title: str) -> None:
    accuracy_matrix = load_accuracy_matrix(accuracy_path)
    ordered_labels, linkage_matrix = build_constrained_global_linkage(accuracy_matrix)
    ordered = accuracy_matrix.loc[ordered_labels, ordered_labels]
    row_colors = pd.Series([GROUP_COLORS[SUBCLASS_GROUPS[label]] for label in ordered_labels], index=ordered_labels)
    display_labels = [DISPLAY_LABELS.get(label, label) for label in ordered_labels]

    cluster_grid = sns.clustermap(
        ordered,
        row_linkage=linkage_matrix,
        col_linkage=linkage_matrix,
        row_colors=row_colors,
        col_colors=row_colors,
        cmap="viridis",
        vmin=0.5,
        vmax=0.8,
        linewidths=0.0,
        figsize=(15.2, 10.2),
        dendrogram_ratio=(0.055, 0.09),
        colors_ratio=(0.022, 0.022),
        cbar_pos=(0.94, 0.30, 0.018, 0.40),
        cbar_kws={"label": "Random forest accuracy value"},
    )
    for ax in [cluster_grid.ax_row_dendrogram, cluster_grid.ax_col_dendrogram]:
        for child in ax.get_children():
            if isinstance(child, mcollections.LineCollection):
                child.set_color("#4a4a4a")
                child.set_linewidth(1.6)

    cluster_grid.ax_heatmap.set_xticklabels(display_labels, rotation=90, fontsize=14)
    cluster_grid.ax_heatmap.set_yticklabels(display_labels, rotation=0, fontsize=14)
    cluster_grid.ax_heatmap.set_xlabel("")
    cluster_grid.ax_heatmap.set_ylabel("")
    cluster_grid.ax_heatmap.tick_params(length=0)
    cluster_grid.ax_heatmap.set_title(title, pad=10, fontsize=18, fontweight="normal")
    cluster_grid.ax_heatmap.set_aspect("equal")
    cluster_grid.ax_heatmap.set_facecolor("white")
    cluster_grid.fig.patch.set_facecolor("white")
    cluster_grid.ax_cbar.tick_params(labelsize=12)
    cluster_grid.ax_cbar.set_ylabel("Random forest accuracy value", fontsize=13)
    draw_group_boundaries(cluster_grid.ax_heatmap, ordered_labels)

    legend_entries = [
        ("Glutamatergic", GROUP_COLORS["Gluta"]),
        ("GABAergic", GROUP_COLORS["GABA"]),
        ("Glial", GROUP_COLORS["Glial"]),
        ("Vascular", GROUP_COLORS["Vascular"]),
    ]
    neuron_end = sum(1 for label in ordered_labels if SUBCLASS_GROUPS.get(label) in {"Gluta", "GABA"})
    total = len(ordered_labels)
    heatmap_pos = cluster_grid.ax_heatmap.get_position()
    new_heatmap_width = heatmap_pos.width * 0.78
    cluster_grid.ax_heatmap.set_position([heatmap_pos.x0, heatmap_pos.y0, new_heatmap_width, heatmap_pos.height])
    heatmap_pos = cluster_grid.ax_heatmap.get_position()
    row_colors_pos = cluster_grid.ax_row_colors.get_position()
    col_colors_pos = cluster_grid.ax_col_colors.get_position()

    row_colors_width = row_colors_pos.width
    row_gap = 0.002
    dendro_gap = 0.002
    row_dendro_width = 0.070
    top_dendro_height = row_dendro_width
    new_row_colors_x0 = heatmap_pos.x0 - row_gap - row_colors_width
    new_row_dendro_x0 = new_row_colors_x0 - dendro_gap - row_dendro_width
    cluster_grid.ax_row_colors.set_position([new_row_colors_x0, heatmap_pos.y0, row_colors_width, heatmap_pos.height])
    cluster_grid.ax_row_dendrogram.set_position([new_row_dendro_x0, heatmap_pos.y0, row_dendro_width, heatmap_pos.height])

    col_gap = 0.002
    cluster_grid.ax_col_colors.set_position([heatmap_pos.x0, heatmap_pos.y1 + col_gap, heatmap_pos.width, col_colors_pos.height])
    cluster_grid.ax_col_dendrogram.set_position([heatmap_pos.x0, heatmap_pos.y1 + col_gap + col_colors_pos.height + dendro_gap, heatmap_pos.width, top_dendro_height])

    cbar_gap = 0.050
    cbar_width = 0.014
    cluster_grid.ax_cbar.set_position([heatmap_pos.x1 + cbar_gap, heatmap_pos.y0 + 0.16 * heatmap_pos.height, cbar_width, 0.54 * heatmap_pos.height])

    legend_ax = cluster_grid.fig.add_axes([new_row_dendro_x0 - 0.02, cluster_grid.ax_col_dendrogram.get_position().y0 + 0.01, 0.13, 0.10])
    legend_ax.axis("off")
    y = 0.90
    for label, color in legend_entries:
        legend_ax.add_patch(Rectangle((0.00, y - 0.07), 0.16, 0.12, color=color, transform=legend_ax.transAxes, linewidth=0))
        legend_ax.text(0.22, y - 0.01, label, transform=legend_ax.transAxes, va="center", fontsize=13)
        y -= 0.22

    cluster_grid.ax_col_dendrogram.text(neuron_end / (2 * total), 1.08, "Neuron", transform=cluster_grid.ax_col_dendrogram.transAxes, ha="center", va="bottom", fontsize=15)
    cluster_grid.ax_col_dendrogram.text((neuron_end + (total - neuron_end) / 2) / total, 1.08, "Non-neuronal", transform=cluster_grid.ax_col_dendrogram.transAxes, ha="center", va="bottom", fontsize=15)
    cluster_grid.ax_row_dendrogram.text(-0.10, 1 - neuron_end / (2 * total), "Neuron", transform=cluster_grid.ax_row_dendrogram.transAxes, rotation=90, va="center", ha="right", fontsize=15)
    cluster_grid.ax_row_dendrogram.text(-0.10, 1 - (neuron_end + (total - neuron_end) / 2) / total, "Non-neuronal", transform=cluster_grid.ax_row_dendrogram.transAxes, rotation=90, va="center", ha="right", fontsize=15)

    cluster_grid.fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(cluster_grid.fig)


def plot_grouped_hierarchical_clustermap(accuracy_path: Path, output_path: Path, title: str) -> None:
    accuracy_matrix = load_accuracy_matrix(accuracy_path)
    distance_matrix = 1.0 - accuracy_matrix.copy()
    np.fill_diagonal(distance_matrix.values, 0.0)
    for row_label in distance_matrix.index:
        for col_label in distance_matrix.columns:
            if row_label != col_label and SUBCLASS_GROUPS.get(row_label) != SUBCLASS_GROUPS.get(col_label):
                distance_matrix.loc[row_label, col_label] += 2.0
    linkage_matrix = linkage(squareform(distance_matrix.values, checks=False), method="average")
    from scipy.cluster.hierarchy import leaves_list

    ordered_labels = accuracy_matrix.index[leaves_list(linkage_matrix)].tolist()
    ordered = accuracy_matrix.loc[ordered_labels, ordered_labels]

    cluster_grid = sns.clustermap(
        ordered,
        row_linkage=linkage_matrix,
        col_linkage=linkage_matrix,
        cmap="viridis",
        vmin=0.5,
        vmax=0.8,
        linewidths=0.0,
        figsize=(11, 10),
        cbar_kws={"label": "Random forest accuracy value"},
        dendrogram_ratio=(0.16, 0.16),
    )
    cluster_grid.ax_heatmap.set_xlabel("")
    cluster_grid.ax_heatmap.set_ylabel("")
    cluster_grid.ax_heatmap.set_title(title, pad=12)
    cluster_grid.fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(cluster_grid.fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot grouped subclass heatmaps and constrained hierarchical dendrogram heatmaps."
    )
    parser.add_argument("--accuracy-matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", type=str, default="")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["grouped", "grouped-clustermap", "grouped-dendrogram"],
        default="grouped-dendrogram",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "grouped":
        plot_grouped_accuracy_heatmap(args.accuracy_matrix, args.output, args.title)
    elif args.mode == "grouped-dendrogram":
        plot_grouped_block_dendrogram_heatmap(args.accuracy_matrix, args.output, args.title)
    else:
        plot_grouped_hierarchical_clustermap(args.accuracy_matrix, args.output, args.title)
    print(f"Hierarchical heatmap: {args.output}")


if __name__ == "__main__":
    main()
