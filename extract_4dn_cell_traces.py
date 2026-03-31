#!/usr/bin/env python3
"""Extract per-cell chromatin trace coordinates from 4DN cell/core tables.

This script is intended for the real 4DN cell-level and DNA-trace tables.
It streams the large trace table in chunks, merges cell subclass annotations,
and writes:

1. a merged long-form table of all trace rows
2. a per-cell manifest with subclass labels
3. one per-cell coordinate file suitable for downstream imputation and tessellation

`--max-cells` is optional and can be used to limit processing volume during development.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import pandas as pd


CELL_KEEP_COLUMNS = [
    "Cell_ID",
    "FOV_ID",
    "Sample_ID",
    "cluster_subclass",
    "cluster_class",
    "neuron_identity",
]

TRACE_KEEP_COLUMNS = [
    "Spot_ID",
    "Trace_ID",
    "X",
    "Y",
    "Z",
    "Chrom",
    "Chrom_Start",
    "Chrom_End",
    "Chrom_order",
    "Cell_ID",
    "FOV_ID",
    "CellID_byFOV",
    "RNA_experiment_ID",
    "DNA_experiment_ID",
    "Sample_ID",
]

OUTPUT_COLUMNS = [
    "cell_label",
    "Cell_ID",
    "cluster_subclass",
    "cluster_class",
    "neuron_identity",
    "FOV_ID",
    "CellID_byFOV",
    "Trace_ID",
    "trace_chromosome",
    "trace_chromatid",
    "Chrom",
    "Chrom_Start",
    "Chrom_End",
    "Chrom_order",
    "X",
    "Y",
    "Z",
    "Spot_ID",
    "RNA_experiment_ID",
    "DNA_experiment_ID",
    "Sample_ID",
]


def parse_4dn_columns(file_path: Path) -> list[str]:
    # 4DN tables store the usable schema in a metadata line rather than a standard header row.
    with file_path.open("r", newline="") as handle:
        for line in handle:
            if line.startswith("##columns=(") and line.rstrip().endswith(")"):
                raw = line.strip()[len("##columns=(") : -1]
                return next(csv.reader([raw]))
    raise ValueError(f"Could not find 4DN ##columns header in {file_path}")


def load_4dn_table(file_path: Path, usecols: Iterable[str] | None = None) -> pd.DataFrame:
    columns = parse_4dn_columns(file_path)
    if usecols is not None:
        usecols = list(usecols)
    return pd.read_csv(
        file_path,
        comment="#",
        header=None,
        names=columns,
        usecols=usecols,
        dtype=str,
        low_memory=False,
    )


def build_cell_metadata(cell_table_path: Path) -> pd.DataFrame:
    cell_df = load_4dn_table(cell_table_path, usecols=CELL_KEEP_COLUMNS)
    cell_df["Cell_ID"] = cell_df["Cell_ID"].astype(str)
    cell_df["FOV_ID"] = cell_df["FOV_ID"].astype(str)
    return cell_df.drop_duplicates(subset=["Cell_ID"]).reset_index(drop=True)


def choose_test_cells_from_trace_order(
    cell_metadata: pd.DataFrame,
    trace_table_path: Path,
    max_cells: int,
    chunk_size: int,
) -> pd.DataFrame:
    # When limiting cells, prefer cells that are actually present in the trace table.
    cell_lookup = cell_metadata.drop_duplicates(subset=["Cell_ID"]).set_index("Cell_ID")
    selected_ids: list[str] = []
    seen_ids: set[str] = set()
    trace_columns = parse_4dn_columns(trace_table_path)

    for chunk in pd.read_csv(
        trace_table_path,
        comment="#",
        header=None,
        names=trace_columns,
        usecols=["Cell_ID"],
        dtype=str,
        chunksize=chunk_size,
        low_memory=False,
    ):
        for cell_id in chunk["Cell_ID"].astype(str):
            if cell_id in seen_ids or cell_id not in cell_lookup.index:
                continue
            seen_ids.add(cell_id)
            selected_ids.append(cell_id)
            if len(selected_ids) >= max_cells:
                return cell_lookup.loc[selected_ids].reset_index()

    if not selected_ids:
        raise RuntimeError("Could not find any overlapping Cell_ID values between the 4DN cell and trace tables.")
    return cell_lookup.loc[selected_ids].reset_index()


def parse_trace_id(trace_id: str) -> tuple[str, str]:
    parts = str(trace_id).split("_")
    if len(parts) >= 4:
        return parts[2], parts[3]
    return "", ""


def ensure_numeric_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def write_per_cell_outputs(
    merged_df: pd.DataFrame,
    per_cell_dir: Path,
    append: bool,
) -> None:
    # Downstream steps work on one cell at a time, so keep a per-cell export here.
    grouped = defaultdict(list)
    for row in merged_df.to_dict(orient="records"):
        grouped[row["cell_label"]].append(row)

    for cell_label, rows in grouped.items():
        output_file = per_cell_dir / f"{cell_label}.tsv"
        mode = "a" if append and output_file.exists() else "w"
        write_header = mode == "w"
        pd.DataFrame(rows, columns=OUTPUT_COLUMNS).to_csv(
            output_file,
            sep="\t",
            index=False,
            mode=mode,
            header=write_header,
        )


def extract_traces(
    cell_table_path: Path,
    trace_table_path: Path,
    output_dir: Path,
    max_cells: int | None,
    chunk_size: int,
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    per_cell_dir = output_dir / "per_cell_traces"
    per_cell_dir.mkdir(parents=True, exist_ok=True)
    for existing_file in per_cell_dir.glob("*.tsv"):
        existing_file.unlink()

    cell_metadata = build_cell_metadata(cell_table_path)
    if max_cells is not None:
        selected_cells = choose_test_cells_from_trace_order(
            cell_metadata=cell_metadata,
            trace_table_path=trace_table_path,
            max_cells=max_cells,
            chunk_size=chunk_size,
        )
    else:
        selected_cells = cell_metadata.copy()

    selected_cells = selected_cells.rename(
        columns={
            "FOV_ID": "cell_table_FOV_ID",
            "Sample_ID": "cell_table_Sample_ID",
        }
    )
    selected_ids = set(selected_cells["Cell_ID"].astype(str))

    combined_output = output_dir / "merged_trace_coordinates.tsv"
    manifest_output = output_dir / "cell_manifest.tsv"
    summary_output = output_dir / "trace_summary.tsv"

    if combined_output.exists():
        combined_output.unlink()
    if manifest_output.exists():
        manifest_output.unlink()
    if summary_output.exists():
        summary_output.unlink()

    trace_columns = parse_4dn_columns(trace_table_path)
    wrote_any_rows = False

    for chunk in pd.read_csv(
        trace_table_path,
        comment="#",
        header=None,
        names=trace_columns,
        usecols=TRACE_KEEP_COLUMNS,
        dtype=str,
        chunksize=chunk_size,
        low_memory=False,
    ):
        chunk["Cell_ID"] = chunk["Cell_ID"].astype(str)
        chunk = chunk[chunk["Cell_ID"].isin(selected_ids)].copy()
        if chunk.empty:
            continue

        chunk = ensure_numeric_columns(
            chunk,
            ["X", "Y", "Z", "Chrom_Start", "Chrom_End", "Chrom_order", "FOV_ID", "CellID_byFOV"],
        )
        merged = chunk.merge(selected_cells, on="Cell_ID", how="left", validate="many_to_one")
        trace_parts = merged["Trace_ID"].map(parse_trace_id)
        merged["trace_chromosome"] = trace_parts.map(lambda x: x[0])
        merged["trace_chromatid"] = trace_parts.map(lambda x: x[1])
        # The trace table already provides the FOV-local cell identifier used by downstream file naming.
        merged["cell_label"] = (
            merged["FOV_ID"].astype("Int64").astype(str) + "_" + merged["CellID_byFOV"].astype("Int64").astype(str)
        )
        merged = merged[OUTPUT_COLUMNS].sort_values(["cell_label", "Chrom", "Chrom_order", "Chrom_Start", "Spot_ID"])

        merged.to_csv(
            combined_output,
            sep="\t",
            index=False,
            mode="a" if wrote_any_rows else "w",
            header=not wrote_any_rows,
        )
        write_per_cell_outputs(merged, per_cell_dir, append=True)
        wrote_any_rows = True

    if not wrote_any_rows:
        raise RuntimeError("No matching trace rows were found for the selected cells.")

    merged_all = pd.read_csv(combined_output, sep="\t", dtype=str)
    merged_all = ensure_numeric_columns(merged_all, ["Chrom_Start", "Chrom_End", "Chrom_order", "Spot_ID"])
    summary = (
        merged_all.groupby(["cell_label", "Cell_ID", "cluster_subclass", "cluster_class", "neuron_identity"], dropna=False)
        .agg(
            loci_count=("Spot_ID", "count"),
            chromosome_count=("Chrom", "nunique"),
            min_start=("Chrom_Start", "min"),
            max_end=("Chrom_End", "max"),
        )
        .reset_index()
        .sort_values(["cell_label", "Cell_ID"])
    )
    summary.to_csv(summary_output, sep="\t", index=False)

    manifest = (
        merged_all[["cell_label", "Cell_ID", "cluster_subclass", "cluster_class", "neuron_identity"]]
        .drop_duplicates()
        .sort_values(["cell_label", "Cell_ID"])
    )
    manifest.to_csv(manifest_output, sep="\t", index=False)

    return combined_output, manifest_output, summary_output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Merge the 4DN cell-level table with the 4DN DNA trace-core table "
            "and write per-cell chromatin trace coordinate files."
        )
    )
    parser.add_argument("--cell-table", type=Path, required=True, help="Path to 4DNFICX8IVEK.csv")
    parser.add_argument("--trace-table", type=Path, required=True, help="Path to 4DNFID46OABK.csv")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for extracted outputs")
    parser.add_argument(
        "--max-cells",
        type=int,
        default=None,
        help="Optional cap on the number of cells processed",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=250000,
        help="Rows per chunk when streaming the large DNA trace table",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    combined_output, manifest_output, summary_output = extract_traces(
        cell_table_path=args.cell_table,
        trace_table_path=args.trace_table,
        output_dir=args.output_dir,
        max_cells=args.max_cells,
        chunk_size=args.chunk_size,
    )
    print(f"Combined trace table: {combined_output}")
    print(f"Cell manifest: {manifest_output}")
    print(f"Summary table: {summary_output}")


if __name__ == "__main__":
    main()
