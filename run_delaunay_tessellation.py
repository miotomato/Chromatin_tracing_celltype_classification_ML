#!/usr/bin/env python3
"""Run Delaunay tessellation on chromosome-specific completed chromatin traces.

Input:
- a directory of per-cell folders
- each per-cell folder contains per-trace `Loci / X / Y / Z` files

Output:
- a long-format table of retained tessellation edges for the requested chromosome
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, QhullError


def parse_trace_id(trace_file: Path) -> tuple[str, str, str, str]:
    parts = trace_file.stem.split("_")
    if len(parts) < 4:
        raise ValueError(f"Unexpected trace file name: {trace_file.name}")
    return parts[0], parts[1], parts[2], parts[3]


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def extract_trace_edges(trace_df: pd.DataFrame, cutoff: float) -> set[tuple[int, int]]:
    trace_df = trace_df.copy()
    trace_df["Loci"] = pd.to_numeric(trace_df["Loci"], errors="coerce")
    trace_df["X"] = pd.to_numeric(trace_df["X"], errors="coerce")
    trace_df["Y"] = pd.to_numeric(trace_df["Y"], errors="coerce")
    trace_df["Z"] = pd.to_numeric(trace_df["Z"], errors="coerce")
    trace_df = trace_df.dropna(subset=["Loci", "X", "Y", "Z"]).sort_values("Loci")
    if len(trace_df) < 4:
        return set()

    points = trace_df[["X", "Y", "Z"]].to_numpy(dtype=float)
    loci = trace_df["Loci"].astype(int).to_numpy()

    try:
        # QJ asks Qhull to joggle nearly coplanar points instead of failing on degenerate geometry.
        simplices = Delaunay(points, qhull_options="QJ").simplices
    except QhullError:
        return set()

    edges: set[tuple[int, int]] = set()
    for simplex in simplices:
        simplex_points = points[simplex]
        simplex_loci = loci[simplex]
        all_pairs = list(itertools.combinations(range(4), 2))
        distances = [euclidean_distance(simplex_points[i], simplex_points[j]) for i, j in all_pairs]
        # Match the original workflow idea by keeping only compact tetrahedra.
        if not all(distance <= cutoff for distance in distances):
            continue
        for i, j in all_pairs:
            edges.add(tuple(sorted((int(simplex_loci[i]), int(simplex_loci[j])))))
    return edges


def run_delaunay_tessellation(
    imputed_trace_dir: Path,
    chromosome: str,
    cutoff: float,
) -> pd.DataFrame:
    edge_rows: list[dict[str, object]] = []

    for cell_dir in sorted(path for path in imputed_trace_dir.iterdir() if path.is_dir()):
        cell_label = cell_dir.name
        for trace_file in sorted(cell_dir.glob("*.txt")):
            _, _, trace_chromosome, chromatid = parse_trace_id(trace_file)
            if trace_chromosome != chromosome:
                continue
            trace_df = pd.read_csv(trace_file, sep="\t")
            trace_edges = extract_trace_edges(trace_df, cutoff=cutoff)
            # Persist edges in long form first; aggregation happens in the next step.
            for loci_1, loci_2 in sorted(trace_edges):
                edge_rows.append(
                    {
                        "cell_label": cell_label,
                        "trace_id": trace_file.stem,
                        "chromosome": trace_chromosome,
                        "chromatid": chromatid,
                        "loci_1": loci_1,
                        "loci_2": loci_2,
                        "edge_id": f"{loci_1}__{loci_2}",
                    }
                )

    if not edge_rows:
        raise RuntimeError(f"No tessellation edges were generated for chromosome {chromosome}.")
    return pd.DataFrame(edge_rows).sort_values(["cell_label", "trace_id", "loci_1", "loci_2"]).reset_index(drop=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run chromosome-specific Delaunay tessellation and export retained trace edges."
    )
    parser.add_argument("--imputed-trace-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chromosome", type=str, required=True, help="Chromosome identifier used in Trace_ID, e.g. 1 or X")
    parser.add_argument("--cutoff", type=float, default=12.0, help="Maximum simplex edge length retained after tessellation")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    edge_df = run_delaunay_tessellation(
        imputed_trace_dir=args.imputed_trace_dir,
        chromosome=args.chromosome,
        cutoff=args.cutoff,
    )
    edge_df.to_csv(args.output, sep="\t", index=False)
    print(f"Tessellation edges: {args.output}")


if __name__ == "__main__":
    main()
