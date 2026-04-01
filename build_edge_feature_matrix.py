#!/usr/bin/env python3
"""Build a sparse binary trace-by-edge feature matrix from tessellation edge tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy import sparse


def load_manifest(manifest_path: Path) -> pd.DataFrame:
    manifest_df = pd.read_csv(manifest_path, dtype=str)
    if "cell_label" not in manifest_df.columns:
        if "label" in manifest_df.columns:
            manifest_df = manifest_df.rename(columns={"label": "cell_label"})
        else:
            raise ValueError("Manifest must contain either 'cell_label' or 'label'.")
    manifest_df["cell_label"] = manifest_df["cell_label"].astype(str)
    manifest_df = manifest_df[manifest_df["cell_label"].notna() & (manifest_df["cell_label"] != "nan")].copy()
    return manifest_df.drop_duplicates(subset=["cell_label"])


def build_sparse_edge_feature_matrix(edge_path: Path, manifest_path: Path) -> tuple[sparse.csr_matrix, pd.DataFrame, pd.DataFrame]:
    edge_df = pd.read_csv(edge_path, sep="	", dtype={"cell_label": str, "trace_id": str, "edge_id": str})
    if edge_df.empty:
        raise RuntimeError("The tessellation edge table is empty.")

    manifest_df = load_manifest(manifest_path)

    sample_ids = pd.Index(sorted(edge_df["trace_id"].astype(str).unique()), name="trace_id")
    feature_ids = pd.Index(sorted(edge_df["edge_id"].astype(str).unique()), name="edge_id")
    sample_to_row = {sample_id: idx for idx, sample_id in enumerate(sample_ids)}
    feature_to_col = {feature_id: idx for idx, feature_id in enumerate(feature_ids)}

    row_idx = edge_df["trace_id"].map(sample_to_row).to_numpy()
    col_idx = edge_df["edge_id"].map(feature_to_col).to_numpy()
    matrix = sparse.coo_matrix(
        ([1] * len(edge_df), (row_idx, col_idx)),
        shape=(len(sample_ids), len(feature_ids)),
        dtype="uint8",
    ).tocsr()
    matrix.data[:] = 1
    matrix.eliminate_zeros()

    trace_metadata = (
        edge_df[["trace_id", "cell_label", "chromosome", "chromatid"]]
        .drop_duplicates(subset=["trace_id"])
        .copy()
    )
    sample_metadata = pd.DataFrame({"trace_id": sample_ids}).merge(trace_metadata, on="trace_id", how="left")

    manifest_columns = [
        column
        for column in ["cell_label", "Cell_ID", "cluster_subclass", "cluster_class", "Mecp2_genotype", "neuron_identity"]
        if column in manifest_df.columns
    ]
    sample_metadata = sample_metadata.merge(
        manifest_df[manifest_columns],
        on="cell_label",
        how="left",
    )
    if "cluster_subclass" in sample_metadata.columns:
        missing_subclass = sample_metadata["cluster_subclass"].isna().sum()
        if missing_subclass:
            raise RuntimeError(f"{missing_subclass} traces could not be assigned to a cell subclass.")
    feature_table = pd.DataFrame({"edge_id": feature_ids})
    return matrix, sample_metadata, feature_table


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a sparse binary trace-by-edge feature matrix from tessellation edge calls."
    )
    parser.add_argument("--edge-table", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--matrix-output", type=Path, required=True)
    parser.add_argument("--sample-metadata-output", type=Path, required=True)
    parser.add_argument("--feature-table-output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.matrix_output.parent.mkdir(parents=True, exist_ok=True)
    matrix, sample_metadata, feature_table = build_sparse_edge_feature_matrix(args.edge_table, args.manifest)
    sparse.save_npz(args.matrix_output, matrix)
    sample_metadata.to_csv(args.sample_metadata_output, sep="	", index=False)
    feature_table.to_csv(args.feature_table_output, sep="	", index=False)
    print(f"Sparse edge matrix: {args.matrix_output}")
    print(f"Sample metadata: {args.sample_metadata_output}")
    print(f"Feature table: {args.feature_table_output}")


if __name__ == "__main__":
    main()
