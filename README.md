# Chromatin Tracing Cell Type Classification ML

This repository contains a chromatin tracing machine learning workflow for cell type classification using chromatin trace topology derived from 4DN chromatin tracing data.

## Workflow

1. Extract cell subclass labels and DNA trace coordinates from 4DN tables.
2. Complete sparse traces using the original imputation workflow.
3. Run Delaunay tessellation on each chromosome-specific trace.
4. Convert retained simplices into pairwise neighbor edges.
5. Build a binary cell-by-edge feature matrix.
6. Train pairwise random forest classifiers between subclasses.
7. Summarize classifier performance as a subclass-by-subclass accuracy matrix.
8. Plot hierarchical clustered heatmaps and learning curves.

## Repository contents

### `extract_4dn_cell_traces.py`
Reads the 4DN cell metadata table and DNA trace table, merges subclass annotations with trace coordinates, and writes:
- a merged long-format trace table
- a cell manifest with subclass labels
- one per-cell coordinate file for downstream processing

### `run_delaunay_tessellation.py`
Runs chromosome-specific Delaunay tessellation on completed trace files and exports retained neighbor edges.

### `build_edge_feature_matrix.py`
Builds a binary cell-by-edge feature matrix from tessellation edge calls and adds cell subclass metadata.

### `run_pairwise_random_forest.py`
Runs pairwise subclass random forest classification from the edge feature matrix and writes:
- a subclass accuracy matrix
- a table of pairwise classification results

### `plot_hierarchical_accuracy_heatmap.py`
Plots a hierarchical clustering heatmap from the subclass accuracy matrix.

### `plot_pairwise_learning_curves.py`
Plots pairwise subclass learning curves from the edge feature matrix.

## Expected inputs

- a 4DN cell metadata table
- a 4DN DNA trace/core table
- completed per-trace `Loci / X / Y / Z` files from the imputation step

## Notes

- The scripts are structured for real data processing.
- The imputation step is not included here and should be provided by the original SnapFISH-impute or equivalent workflow.
- If augmentation is enabled in the modeling or learning-curve steps, the outputs should be treated only as workflow diagnostics rather than biological results.
