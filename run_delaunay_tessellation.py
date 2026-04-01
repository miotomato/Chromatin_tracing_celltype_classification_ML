#!/usr/bin/env python3
"""Run Delaunay tessellation on chromosome-specific completed chromatin traces."""

from __future__ import annotations

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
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
    simplex_pairs = list(itertools.combinations(range(4), 2))
    for simplex in simplices:
        simplex_points = points[simplex]
        simplex_loci = loci[simplex]
        distances = [euclidean_distance(simplex_points[i], simplex_points[j]) for i, j in simplex_pairs]
        # Keep only compact tetrahedra so retained edges reflect local chromatin neighborhoods.
        if not all(distance <= cutoff for distance in distances):
            continue
        for i, j in simplex_pairs:
            edges.add(tuple(sorted((int(simplex_loci[i]), int(simplex_loci[j])))))
    return edges


def process_trace_file(task: tuple[Path, str, float]) -> list[dict[str, object]]:
    trace_file, chromosome, cutoff = task
    cell_label = trace_file.parent.name
    chromatid = trace_file.stem.rsplit("_", 1)[-1]
    trace_df = pd.read_csv(trace_file, sep="	")
    trace_edges = extract_trace_edges(trace_df, cutoff=cutoff)
    rows: list[dict[str, object]] = []
    for loci_1, loci_2 in sorted(trace_edges):
        rows.append(
            {
                "cell_label": cell_label,
                "trace_id": trace_file.stem,
                "chromosome": chromosome,
                "chromatid": chromatid,
                "loci_1": loci_1,
                "loci_2": loci_2,
                "edge_id": f"{loci_1}__{loci_2}",
            }
        )
    return rows


def collect_trace_files(imputed_trace_dir: Path) -> list[Path]:
    return sorted(
        trace_file
        for cell_dir in imputed_trace_dir.iterdir()
        if cell_dir.is_dir()
        for trace_file in cell_dir.glob("*.txt")
    )


def run_delaunay_tessellation(imputed_trace_dir: Path, chromosome: str, cutoff: float, workers: int) -> pd.DataFrame:
    trace_files = collect_trace_files(imputed_trace_dir)
    tasks = [(trace_file, chromosome, cutoff) for trace_file in trace_files]
    edge_rows: list[dict[str, object]] = []

    if workers == 1:
        for task in tasks:
            edge_rows.extend(process_trace_file(task))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for rows in executor.map(process_trace_file, tasks, chunksize=100):
                edge_rows.extend(rows)

    if not edge_rows:
        raise RuntimeError(f"No tessellation edges were generated for chromosome {chromosome}.")
    return pd.DataFrame(edge_rows).sort_values(["trace_id", "loci_1", "loci_2"]).reset_index(drop=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run chromosome-specific Delaunay tessellation and export retained trace edges."
    )
    parser.add_argument("--imputed-trace-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chromosome", type=str, required=True, help="Chromosome identifier used in Trace_ID, e.g. 1 or X")
    parser.add_argument("--cutoff", type=float, default=12.0, help="Maximum simplex edge length retained after tessellation")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes used to tessellate traces")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    edge_df = run_delaunay_tessellation(
        imputed_trace_dir=args.imputed_trace_dir,
        chromosome=args.chromosome,
        cutoff=args.cutoff,
        workers=args.workers,
    )
    edge_df.to_csv(args.output, sep="	", index=False)
    print(f"Tessellation edges: {args.output}")


if __name__ == "__main__":
    main()
