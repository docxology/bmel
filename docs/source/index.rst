bmel: Linear-Space Balanced Minimum Evolution
=============================================

**bmel** is a standalone Python/Cython library and Linux command-line tool for
large-scale phylogenetic tree reconstruction, refinement, placement, tree
fusing, and divide-and-conquer under the **Balanced Minimum Evolution (BME)**
criterion (Pauplin 2000; Desper & Gascuel 2002).

By eliminating the quadratic :math:`O(n^2)` average subtree-distance matrix
(:math:`\Delta`) used in FastME and ``scikit-bio``, and supporting matrix-free
on-the-fly evolutionary distance computation directly from sequence alignments,
``bmel`` scales exact BME, NNI, and SPR to hundreds of thousands of taxa—and
scales recursive divide-and-conquer BME to millions of taxa—in linear working
memory.

Key Capabilities
----------------

- **Exact** :math:`\Delta`\ **-Free & Radius-**:math:`R` **BME** (:func:`bmel.bme`) —
  :math:`O(n)` working memory, mathematically identical to Desper & Gascuel
  (2002), with optional single-pass Radius-:math:`R` streaming (``radius=R``),
  sequential growth from a ``backbone`` tree, and multi-start taxon shuffling
  with optional tree fusing (``starts=k, fuse=True``).
- **Exact** :math:`\Delta`\ **-Free Balanced NNI** (:func:`bmel.nni`) —
  :math:`O(n)` working memory (~50 MB above input ``dm`` at :math:`n = 20{,}000`),
  with both exact steepest descent (``batch=False``) and simultaneous disjoint
  rounds (``batch=True``).
- **Heavy-Light Exact & Radius-**:math:`r` **Balanced SPR** (:func:`bmel.spr`) —
  :math:`O(n \log n)` working memory (~160 MB above ``dm`` at
  :math:`n = 20{,}000`) and :math:`O(n^2)` time per round, matching Hordijk &
  Gascuel (2005) / FastME 2.0 exactly in ``batch=False`` mode.
- **Exact Fixed-Backbone BME Placement** (:func:`bmel.place`,
  :class:`bmel.Placements`) — :math:`O(Q \cdot B)` time and :math:`O(B)` memory
  exact placement onto a reference backbone tree, exporting ``.jplace`` v3 JSON
  (Matsen et al. 2012) or grafting directly into a binary :class:`~bmel.Tree`.
- **Exact BME Tree-Fusing** (:func:`bmel.fuse`) — adapts Goloboff (1999) tree
  fusing to BME using 128-bit XOR split hashing, exact :math:`O(n)` Pauplin
  internal-clade scoring, and strict ``float64`` verification.
- **Virtual-Anchor Divide-and-Conquer BME** (:func:`bmel.dnc`) —
  :math:`O(N \log N)` time and :math:`O(N)` RAM recursive divide-and-conquer
  that recovers both topology and branch lengths 100% exactly on additive trees.
- **Matrix-Free Sequence Distances** (:class:`bmel.LazyDistanceMatrix`,
  :func:`bmel.align_dists`) — bit-packed 3-bit DNA/RNA bit-planes and
  byte-packed protein kernels with OpenMP parallelism from FASTA or PHYLIP
  alignments (plain, ``.gz``, ``.xz``, ``.bz2``).
- **Standalone & Zero-Bloat** — requires only ``numpy>=2.0``, with built-in
  Newick, ``.jplace``, PHYLIP distance matrix, FASTA, and PHYLIP alignment I/O,
  plus seamless optional ``scikit-bio`` interoperability.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   installation
   quickstart
   cli
   algorithms
   api
   references
