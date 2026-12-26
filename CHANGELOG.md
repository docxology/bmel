# Changelog

## [Unreleased]


## 0.4.0

### Highlights
- **Refined 6-function public Python API:**
  - Renamed `bmel.bnni` $\to$ `bmel.nni` and `bmel.bspr` $\to$ `bmel.spr`.
  - **`bmel.place(tree, dm, ...)` & `bmel.Placements`:** OpenMP-parallel exact
    fixed-backbone BME phylogenetic placement (`bal_place_batch` Cython kernel),
    with native zero-dependency `.jplace` v3 JSON export (`.to_jplace()`,
    `.write_jplace()`, Matsen et al. 2012) and $O(B + Q)$ `.graft()`.
  - **`bmel.fuse(trees, dm, ...)`:** Exact BME Tree-Fusing (Goloboff 1999
    adapted to BME) using deterministic 128-bit XOR clade hashing, exact $O(n)$
    Pauplin internal-clade scoring, and strict `float64` verification
    ($L_{\text{fused}} \le \min_k L_k$).
  - **`bmel.dnc(dm, max_size=10000, ...)`:** Recursive Virtual-Anchor
    Divide-and-Conquer BME ($O(N \log N)$ time, $O(N)$ RAM) with exact
    radial-corrected branch lengths (100% exact topology & branch-length
    recovery on additive trees), hybrid thread-pool/OpenMP cluster parallelism,
    optional top-level `backbone`, per-level `nni`/`spr`, and multi-start
    `starts`/`fuse`.
  - **`bmel.bme(...)` extensions:** Added `backbone` (exact sequential growth
    from an existing backbone tree), `starts` (multi-start shuffled taxon
    orderings), `fuse`, and `seed`.
- **Enhanced `LazyDistanceMatrix`:** Added `subset()` / `reorder()`,
  zero-copy L3-cached `cross_block()` across all backends (DNA/RNA, protein,
  features, dense, condensed, virtual anchors, callables), and $O(N \cdot L)$
  raw-data `deduplicate()` (exposed via opt-in `dedup=True` in `bme`/`dnc` and
  `--dedup` in the CLI, re-attaching duplicates as balanced zero-length binary
  subtrees), eliminating full-$N$ copies in `place` and `dnc` and removing the
  last optional `scipy` call from `to_dense()`.
- **Expanded Linux CLI (`bmel`):** Added `--backbone` (`-b`), `--place`,
  `--graft`, `--divide`, `--dedup`, `--starts`, `--fuse`, `--fuse-trees`, and
  `--seed` (with `--nni`/`--spr` seamlessly refining each `--divide` subproblem).
- **Bug fixes & performance audit:** Fixed `int32_t` overflow in `f81` base
  counts (`int64_t`), `#ifdef _OPENMP` portability guards, `NaN` guards in
  `nni`/`spr`, spine-only `adku` + `ad2`-only initialization, single-pass
  column-sliced parallel NNI matvec, adaptive incremental batch NNI, single
  preorder rebuild per SPR batch round, and division-free pre-normalized
  `cosine`.

## 0.3.0

### Highlights
- **Standalone packaging & CLI:** Packaged `bmel` as an independent Python/Cython
  library (`dependencies = ["numpy>=2.0"]` only) with a full Linux command-line
  interface (`bmel` / `python -m bmel`) and Sphinx documentation.
- **Native zero-dependency I/O (`_io.py` & `bmel.Tree`):**
  - Iterative Newick reader/writer (`read_newick`, `write_newick`, `Tree`).
  - Dense and streaming lower-triangular PHYLIP distance matrix I/O
    (`read_phylip_dm`, `write_phylip_dm`, `iter_phylip_lower_rows`).
  - FASTA and PHYLIP alignment readers (single-line, sequential, interleaved,
    and strict 10-character PHYLIP, with transparent `.gz`, `.xz`, `.bz2` support).
  - Seamless optional duck-typed interoperability with `scikit-bio`
    (`DistanceMatrix`, `TreeNode`).
- **Phase 3 ($\Delta$-Free Exact BNNI & Heavy-Light BSPR):**
  - `_c_bnni.pyx` / `bmel.bnni`: $O(n)$ RAM exact BNNI (`ad2` + `ad3`), supporting
    exact steepest descent (`batch=False`) and simultaneous disjoint rounds
    (`batch=True`) with exact `float64` rollback guard.
  - `_c_bspr.pyx` / `bmel.bspr`: $O(n \log n)$ RAM, $O(n^2)$ time/round
    Heavy-Light Exact Unbounded BSPR and Radius-$r$ Bounded BSPR (`max_dist=r`),
    with `batch=False` and `batch=True`.
- **Phase 2 (Radius-$R$ Sparse $\Delta_R$ BME):**
  - `_c_radius_r.pyx` / `bmel.bme(..., radius=R)`: Single-pass streaming BME
    evaluating each pairwise distance strictly once via an open-addressing hash
    table.
- **Phase 1 (Matrix-Free `LazyDistanceMatrix` & `align_dists`):**
  - `_c_lazy_dm.pyx`: Portable Cython + OpenMP 3-bit DNA/RNA bit-plane and
    byte-packed protein distance kernels (`pdist`, `jc69`, `k2p`, `f81`, `jc20`,
    `hamming`, gamma rate heterogeneity, `max_dist` clamping).
  - `_c_bme_dfree.pyx` / `bmel.bme`: Exact $\Delta$-Free BME in $O(n)$ working RAM.
