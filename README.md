# Genus of Traceable Graphs

This script (genus.py) computes the genus of an embedding of a traceable graph from its chords (edges not on the fixed Hamiltonian path). It can also produce genus-by-position along the Hamiltonian path. Two implementations are provided (boundary-walk and cached) that agree in results and differ only in speed.

- [Mathematical Background (HTML)](https://mariamarchwicka.github.io/genus/mathematical_background.html)
- [Input format](#input-format)
- [Setup](#setup)
- [Usage](#usage)
- [Algorithm overview](#algorithm-overview)
- [Code structure](#code-structure)

## Input format

CSV files under directory `INPUT_DIR` (default: `local_data`) with extension `EXT` (default: `.csv`); one graph per file, no header. Each row is a pair of integers `u,v` representing a chord whose endpoints lie on the Hamiltonian path. Vertices are labeled by integers in path order. Neighbor chords (|u−v|=1) are ignored by the algorithm.

## Setup

1. Python 3.10+ recommended.
2. Quick start (creates venv and installs deps):

```
./setup.sh
```

Manual alternative:

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the genus routines over all CSVs in `local_data/`:

```
python genus.py
```

Or provide a file with graph ids (filenames without extension), one per line:

```
python genus.py graph_list.txt
```

Output is printed to stdout. Tracing profiles for key routines are written as JSON (e.g., `boundary_algorithm.json`, `cache_boundary_algorithm.json`, `genus_only_trace.json`) for optional performance inspection with VizTracer.

## Algorithm overview

Reading and normalization (NumPy):
- Read chords as an N×2 integer array from CSV.
- Sort endpoints within each chord so `u <= v`.
- Sort rows lexicographically by columns: primary key = end vertex (second column), secondary key = start vertex (first column).
- Drop duplicate rows; drop neighbor chords with `v - u <= 1`.

Two aligned arrays are maintained:
- `self.chords`: filtered original vertex IDs (used to know where each chord ends in the original labeling).
- `self.r_form_chords`: a copy transformed to R-form:
  1) Vertex splitting in two passes to ensure each vertex appears at most once per column (handle start-duplicates first, then end-duplicates and a special cross-column case). IDs are shifted high-to-low to avoid collisions.
  2) Relabel vertices to consecutive IDs via rank of the flattened array; re-sort by `(end, start)`.
  3) Reorder `self.chords` by the same index so rows in both arrays stay aligned.

Genus computation:
- Boundary-walk (total genus): build a map `vertex_id -> (row, axis)` over `self.r_form_chords`. Walk boundary cycles on a 2×2 per-chord state array by alternating chord-jumps and path-steps (±1 with cyclic wrap). With `m` chords and `b` boundary components, genus = `(1 + m - b) / 2`.
- Genus-by-position (naive): iterate vertices `i` in original labeling; include chords with original end `<= i+1`; when chord count grows, relabel that subset to consecutive IDs and recompute genus; append the current genus to the series.
- Genus-by-position (cached): iterate chords in `self.r_form_chords`; maintain a `jumps` dict linking chord endpoints and memoized shortcuts. A new chord increases genus iff it has one boundary; fill positions between chord endpoints with the current genus.

## Code structure

- `RibbonGraph`: preprocessing to R-form (vertex splitting and relabeling), boundary-walk genus computation, and per-position genus via vertex iteration.
- `CachedRibbonGraph`: overrides per-position computation to iterate over chords with memoized chord "jumps" for speed.
