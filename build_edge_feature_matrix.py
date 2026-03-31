#!/usr/bin/env python3
"""Build a binary cell-by-edge feature matrix from tessellation edge tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build_edge_feature_matrix(edge_path: Path, manifest_path: Path) -> pd.DataFrame:
    edge_df = pd.read_csv(edge_path, sep="\t", dtype=str)
    manifest_df = pd.read_csv(manifest_path, sep="\t", dtype=str).set_index("cell_label")

    edge_sets: dict[str, set[str]] = {}
    for cell_label, cell_edges in edge_df.groupby("cell_label"):
        edge_sets[cell_label] = set(cell_edges["edge_id"].astype(str))

    # Every unique edge observed across all cells becomes one binary feature column.
    all_edges = sorted({edge_id for cell_edges in edge_sets.values() for edge_id in cell_edges})
    matrix_rows: list[dict[str, object]] = []

    for cell_label, cell_edges in sorted(edge_sets.items()):
        row = {edge_id: 0 for edge_id in all_edges}
        for edge_id in cell_edges:
            row[edge_id] = 1
        row["cell_label"] = cell_label
        if cell_label in manifest_df.index:
            row["cluster_subclass"] = manifest_df.loc[cell_label, "cluster_subclass"]
            row["cluster_class"] = manifest_df.loc[cell_label, "cluster_class"]
            row["neuron_identity"] = manifest_df.loc[cell_label, "neuron_identity"]
        else:
            row["cluster_subclass"] = pd.NA
            row["cluster_class"] = pd.NA
            row["neuron_identity"] = pd.NA
        matrix_rows.append(row)

    if not matrix_rows:
        raise RuntimeError("No cells were found in the tessellation edge table.")
    return pd.DataFrame(matrix_rows).sort_values("cell_label").reset_index(drop=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a binary edge feature matrix from tessellation edge calls."
    )
    parser.add_argument("--edge-table", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    edge_matrix = build_edge_feature_matrix(args.edge_table, args.manifest)
    edge_matrix.to_csv(args.output, sep="\t", index=False)
    print(f"Edge feature matrix: {args.output}")


if __name__ == "__main__":
    main()
