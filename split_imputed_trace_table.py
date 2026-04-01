#!/usr/bin/env python3
"""Split a long-format imputed trace table into per-cell, per-trace coordinate files.

This is useful when the imputation step produces one chromosome-wide long table
with columns such as:

- `haploid`: trace identifier, e.g. `bio1_156_20_1`
- `pos`: ordered locus index
- `x`, `y`, `z`: 3D coordinates

The script writes one `Loci / X / Y / Z` file per trace inside a directory for
the parent cell label.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def split_imputed_trace_table(
    input_table: Path,
    output_dir: Path,
    trace_column: str,
    loci_column: str,
    x_column: str,
    y_column: str,
    z_column: str,
) -> pd.DataFrame:
    df = pd.read_csv(input_table, sep="\t", dtype=str)
    required = {trace_column, loci_column, x_column, y_column, z_column}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []

    for trace_id, trace_df in df.groupby(trace_column, sort=True):
        parent_cell_label = str(trace_id).rsplit("_", 1)[0]
        cell_dir = output_dir / parent_cell_label
        cell_dir.mkdir(parents=True, exist_ok=True)

        out_df = trace_df[[loci_column, x_column, y_column, z_column]].copy()
        out_df.columns = ["Loci", "X", "Y", "Z"]
        out_df["Loci"] = pd.to_numeric(out_df["Loci"], errors="coerce").astype("Int64")
        out_df["X"] = pd.to_numeric(out_df["X"], errors="coerce")
        out_df["Y"] = pd.to_numeric(out_df["Y"], errors="coerce")
        out_df["Z"] = pd.to_numeric(out_df["Z"], errors="coerce")
        out_df = out_df.dropna().sort_values("Loci").reset_index(drop=True)

        output_path = cell_dir / f"{trace_id}.txt"
        out_df.to_csv(output_path, sep="\t", index=False)

        summary_rows.append(
            {
                "cell_label": parent_cell_label,
                "trace_id": trace_id,
                "loci_count": len(out_df),
                "output_path": str(output_path),
            }
        )

    return pd.DataFrame(summary_rows).sort_values(["cell_label", "trace_id"]).reset_index(drop=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Split a long-format imputed coordinate table into per-cell, per-trace coordinate files."
    )
    parser.add_argument("--input-table", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--trace-column", type=str, default="haploid")
    parser.add_argument("--loci-column", type=str, default="pos")
    parser.add_argument("--x-column", type=str, default="x")
    parser.add_argument("--y-column", type=str, default="y")
    parser.add_argument("--z-column", type=str, default="z")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary_df = split_imputed_trace_table(
        input_table=args.input_table,
        output_dir=args.output_dir,
        trace_column=args.trace_column,
        loci_column=args.loci_column,
        x_column=args.x_column,
        y_column=args.y_column,
        z_column=args.z_column,
    )
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.summary_output, sep="\t", index=False)
    print(f"Trace split summary: {args.summary_output}")


if __name__ == "__main__":
    main()
