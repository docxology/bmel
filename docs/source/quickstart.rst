Python Quickstart
=================

``bmel`` provides a compact, NumPy-native Python API centered around six
high-level functions—:func:`bmel.bme`, :func:`bmel.nni`, :func:`bmel.spr`,
:func:`bmel.place`, :func:`bmel.fuse`, and :func:`bmel.dnc`—together with
:class:`bmel.Tree`, :class:`bmel.Placements`, and
:class:`bmel.LazyDistanceMatrix`.

Which Function Should I Use?
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 36 32 32

   * - Your Goal
     - Python Function
     - CLI Equivalent
   * - Build an exact tree (up to ~100k taxa)
     - ``bmel.bme(dm)``
     - ``bmel -i FILE -o out.nwk``
   * - Fast single-pass tree from a wide MSA or huge ``.phy.gz``
     - ``bmel.bme(dm, radius=10)``
     - ``bmel -i FILE --radius 10``
   * - Polish a tree with NNI / SPR local search
     - ``bmel.nni(tree, dm)`` / ``bmel.spr(tree, dm)``
     - ``--nni`` / ``--spr --batch``
   * - Reduce taxon-order sensitivity via multi-start + fusing
     - ``bmel.bme(dm, starts=5, fuse=True)`` / ``bmel.fuse(trees, dm)``
     - ``--starts 5 --fuse`` / ``--fuse-trees``
   * - Place new sequences onto an existing backbone tree
     - ``bmel.place(backbone, dm)``
     - ``-b bb.nwk --place`` (add ``--graft`` for Newick)
   * - Build an ultra-large tree (100k–millions of taxa)
     - ``bmel.dnc(dm, max_size=10000, nni=True)``
     - ``--divide 10000 --nni --batch``

1. From an In-Memory Distance Matrix
------------------------------------

Pass either a plain square 2D NumPy array or a ``(dm, ids)`` tuple:

.. code-block:: python

   import numpy as np
   import bmel

   dm = np.array([
       [0.0, 0.2, 0.6, 0.6],
       [0.2, 0.0, 0.6, 0.6],
       [0.6, 0.6, 0.0, 0.2],
       [0.6, 0.6, 0.2, 0.0],
   ])
   ids = ["TaxonA", "TaxonB", "TaxonC", "TaxonD"]

   tree = bmel.bme((dm, ids))
   print(tree)                  # Tree(n_taxa=4, total_length=0.8)
   print(tree.to_newick())      # Newick string
   tree.write("tree.nwk")       # Save to disk

2. Directly from a FASTA or PHYLIP Alignment (Matrix-Free)
----------------------------------------------------------

For large alignments, :meth:`bmel.LazyDistanceMatrix.from_msa` packs DNA/RNA
sequences into 3-bit bit-planes (or proteins into 1-byte canonical codes) and
computes pairwise distances on the fly without ever allocating an
:math:`O(n^2)` distance matrix:

.. code-block:: python

   import bmel

   dm = bmel.LazyDistanceMatrix.from_msa(
       "alignment.fa.gz",   # FASTA or PHYLIP (.gz/.xz/.bz2 supported)
       metric="jc69",       # pdist, jc69, k2p, f81, jc20, hamming
       max_dist=5.0,        # clamp saturated / zero-overlap pairs
       threads=8,
   )

   # Reconstruct + refine in near-linear memory
   tree = bmel.bme(dm, threads=8)
   tree = bmel.nni(tree, dm, batch=True, threads=8)
   tree = bmel.spr(tree, dm, max_dist=8, batch=True, threads=8)
   tree.write("refined.nwk")

For very wide alignments (e.g., thousands of sites), accelerate initial tree
construction with single-pass Radius-:math:`R` BME (``radius=10``), then polish
with exact NNI and SPR:

.. code-block:: python

   tree = bmel.bme(dm, radius=10, threads=8)
   tree = bmel.nni(tree, dm, batch=True, threads=8)
   tree = bmel.spr(tree, dm, max_dist=8, batch=True, threads=8)

3. Multi-Start Taxon Shuffling & Exact BME Tree-Fusing
------------------------------------------------------

Because greedy stepwise BME depends on taxon addition order, running multiple
shuffled starts and fusing shared clades often yields a shorter tree than any
single start:

.. code-block:: python

   import bmel

   # Run 5 random taxon orderings and fuse them via Goloboff (1999) BME fusing
   tree, stats = bmel.bme(
       "distances.phy.gz",
       starts=5,
       fuse=True,
       seed=42,
       threads=8,
       return_stats=True,
   )

   # Or fuse arbitrary user-supplied candidate trees
   fused = bmel.fuse(["tree1.nwk", "tree2.nwk", "tree3.nwk"], "distances.phy.gz")

4. Exact Fixed-Backbone Phylogenetic Placement
----------------------------------------------

Place query taxa onto a fixed binary backbone tree under exact BME, write a
standard ``.jplace`` v3 JSON file, or graft queries directly onto the backbone:

.. code-block:: python

   import bmel

   dm = bmel.LazyDistanceMatrix.from_msa("all_seqs.fa.gz", metric="k2p", max_dist=5.0)
   pl = bmel.place("backbone.nwk", dm, threads=8)

   pl.write_jplace("placements.jplace")   # Matsen et al. (2012) .jplace v3 JSON
   grafted = pl.graft()                   # Binary bmel.Tree on backbone + queries
   grafted.write("grafted.nwk")

   # Or grow the backbone sequentially (exact stepwise BME starting from backbone)
   grown = bmel.bme(dm, backbone="backbone.nwk", threads=8)

5. Virtual-Anchor Divide-and-Conquer for Ultra-Large Datasets
-------------------------------------------------------------

For hundreds of thousands to millions of taxa, :func:`bmel.dnc` achieves
:math:`O(N \log N)` runtime and strictly :math:`O(N)` working memory:

.. code-block:: python

   import bmel

   dm = bmel.LazyDistanceMatrix.from_msa("silva_1m.fa.gz", metric="k2p", max_dist=5.0)
   tree, stats = bmel.dnc(
       dm,
       max_size=10000,
       nni=True,
       batch=True,
       threads=32,
       return_stats=True,
   )
   tree.write("silva_1m.nwk")

6. Refining an Existing Newick Tree
-----------------------------------

Start from any strictly bifurcating rooted or unrooted Newick tree (file path
or string) and inspect convergence statistics via ``return_stats=True``:

.. code-block:: python

   import bmel

   init_tree = bmel.Tree.from_newick("initial.nwk")

   # Exact steepest-descent NNI & unbounded SPR (matches FastME 2.0)
   tree, nni_stats = bmel.nni(init_tree, "distances.phy", batch=False, return_stats=True)
   tree, spr_stats = bmel.spr(tree, "distances.phy", batch=False, return_stats=True)

   print("NNI swaps:", nni_stats["n_swaps"], "L:", nni_stats["final_L"])
   print("SPR moves:", spr_stats["n_moves"], "L:", spr_stats["final_L"])

7. Optional ``scikit-bio`` Interoperability
-------------------------------------------

If ``scikit-bio`` is installed, ``bmel`` accepts ``skbio.DistanceMatrix``
(dense or condensed) and ``skbio.TreeNode`` natively via duck typing, and
converts back via :meth:`bmel.Tree.to_skbio`:

.. code-block:: python

   from skbio import DistanceMatrix
   import bmel

   sk_dm = DistanceMatrix.read("distances.phy", format="phylip_dm")
   tree = bmel.bme(sk_dm)
   tree = bmel.nni(tree, sk_dm)
   sk_tree = tree.to_skbio()
