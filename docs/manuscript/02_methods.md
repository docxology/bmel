# Methods and interfaces

- **Exact and radius-R BME** (`bme`): O(n) working memory with optional
  single-pass radius-R heuristic, backbone growth, and multi-start ordering
  with fusing.
- **Balanced NNI** (`nni`): exact steepest-descent (`batch=False`) and
  simultaneous disjoint rounds (`batch=True`), O(n) working memory.
- **Balanced SPR** (`spr`): O(n log n) working memory with optional regraft
  radius cap and batched rounds.
- **Placement** (`place`): exact fixed-backbone BME placement exporting
  `.jplace` v3 JSON or grafting into Newick.
- **Tree fusing** (`fuse`): BME tree fusing with 128-bit XOR clade hashing and
  float64 cost verification.
- **Divide-and-conquer** (`dnc`): virtual-anchor recursive placement with
  exact topology and branch-length recovery on additive trees.
- **Matrix-free distances** (`LazyDistanceMatrix`, `align_dists`): bit-packed
  DNA/RNA and byte-packed protein arrays with OpenMP-parallel row computation
  from FASTA or PHYLIP inputs, including compressed streams.
