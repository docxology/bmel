Command-Line Interface
======================

Installing ``bmel`` provides the ``bmel`` executable (equivalent to
``python -m bmel``). It reads a sequence alignment (FASTA or PHYLIP) or a
PHYLIP distance matrix and supports exact BME, single-pass Radius-:math:`R` BME,
NNI/SPR refinement, multi-start tree fusing, exact fixed-backbone placement
(``.jplace`` or grafted Newick), and recursive Virtual-Anchor Divide-and-Conquer.

Input format and transparent decompression (``.gz``, ``.xz``, ``.bz2``) are
detected automatically from file headers and extensions.

Usage Examples
--------------

Exact BME tree from a PHYLIP distance matrix:

.. code-block:: bash

   bmel -i distances.phy.gz -o tree.nwk -v

End-to-end DNA alignment to refined tree (Exact BME + NNI + batch SPR):

.. code-block:: bash

   bmel -i alignment.fa.gz --metric jc69 --max-dist 5.0 \
        --nni --spr --batch --threads 16 -o tree.nwk -v

Multi-start BME with exact BME Tree-Fusing:

.. code-block:: bash

   bmel -i distances.phy.gz --starts 5 --fuse --seed 42 \
        --nni --spr --batch --threads 16 -o tree.nwk -v

Exact fixed-backbone phylogenetic placement (``.jplace`` v3 or grafted Newick):

.. code-block:: bash

   bmel -i alignment.fa.gz --metric k2p --max-dist 5.0 \
        -b backbone.nwk --place -o placements.jplace -v

   bmel -i alignment.fa.gz --metric k2p --max-dist 5.0 \
        -b backbone.nwk --place --graft -o grafted.nwk -v

Recursive Virtual-Anchor Divide-and-Conquer BME (:math:`O(N \log N)` time):

.. code-block:: bash

   bmel -i silva_1m.fa.gz --metric k2p --max-dist 5.0 \
        --divide 10000 --nni --batch --threads 32 -o tree.nwk -v

Refine an existing Newick tree or fuse multiple candidate trees:

.. code-block:: bash

   bmel -i distances.phy -t initial.nwk --nni --spr -o refined.nwk -v
   bmel -i distances.phy --fuse-trees t1.nwk t2.nwk t3.nwk -o fused.nwk -v

Stream a large compressed PHYLIP distance matrix in one pass (no dense matrix
in RAM):

.. code-block:: bash

   bmel -i silva_50k.phy.gz --radius 10 --threads 16 -o tree.nwk -v

Compute pairwise evolutionary distances only (from a PHYLIP or FASTA MSA):

.. code-block:: bash

   bmel -i alignment.phy --metric k2p --max-dist 5.0 --dist-only -o distances.phy

Command-Line Options
--------------------

Input / Output
^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Flag
     - Description
   * - ``-i``, ``--input PATH``
     - **(Required)** Input MSA (FASTA or PHYLIP) or PHYLIP distance matrix
       (``.gz``, ``.xz``, ``.bz2`` supported).
   * - ``-o``, ``--output PATH``
     - Output Newick tree file (or ``.jplace`` JSON with ``--place``, or PHYLIP
       distance matrix with ``--dist-only``). Defaults to ``-`` (stdout).
   * - ``-t``, ``--init-tree PATH``
     - Existing full-taxon Newick tree file. Skips initial construction and runs
       ``--nni`` and/or ``--spr`` refinement.
   * - ``-b``, ``--backbone PATH``
     - Existing subset backbone Newick tree file. Use with ``--place`` for
       fixed-backbone placement, with ``--divide`` as the top-level backbone,
       or alone to grow sequentially via exact BME.
   * - ``--fuse-trees PATH [...]``
     - Fuse two or more existing Newick tree files on the same taxa via exact
       BME Tree-Fusing.
   * - ``--input-format FMT``
     - Explicit format: ``auto`` (default), ``fasta``, ``phylip-aln``, or
       ``phylip-dm``.
   * - ``--dist-only``
     - Compute pairwise distances from an alignment and write a lower-triangular
       PHYLIP distance matrix.

Workflows (Placement, Divide-and-Conquer & Multi-Start)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Flag
     - Description
   * - ``--place``
     - Place query taxa onto ``--backbone`` under exact BME and write a
       ``.jplace`` v3 JSON file.
   * - ``--graft``
     - Combined with ``--place``, graft placed queries onto the backbone and
       output a binary Newick tree instead of ``.jplace``.
   * - ``--divide MAX_SIZE``
     - Run recursive Virtual-Anchor Divide-and-Conquer BME (:func:`bmel.dnc`)
       with maximum subproblem size ``MAX_SIZE`` (:math:`\ge 4`). Combine with
       ``--nni`` and/or ``--spr`` to refine each subproblem at every recursion
       level.
   * - ``--starts K``
     - Number of randomly shuffled taxon-order starts (``0`` = original order;
       ``K >= 1`` returns the shortest or fused tree).
   * - ``--fuse``
     - With ``--starts >= 2``, combine candidate trees via exact BME
       Tree-Fusing (Goloboff 1999).
   * - ``--seed INT``
     - Random seed controlling taxon-order shuffling for ``--starts``.

Sequence Distance Options (MSA Inputs)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Flag
     - Description
   * - ``--seqtype TYPE``
     - Sequence alphabet: ``auto`` (default), ``nucl``, ``dna``, ``rna``,
       ``protein``, or ``generic``.
   * - ``--metric NAME``
     - Evolutionary distance metric: ``pdist`` (default), ``jc69``, ``k2p``,
       ``f81``, ``jc20``, or ``hamming``.
   * - ``--gamma FLOAT``
     - Optional gamma shape parameter (:math:`\alpha > 0`) for rate
       heterogeneity across sites.
   * - ``--max-dist FLOAT``
     - Clamp saturated, zero-overlap, or extreme distances to this upper bound
       (e.g., ``1.0`` for ``pdist``, ``5.0`` for DNA ``jc69``/``k2p``, ``20.0``
       for protein ``jc20``). Default: ``None`` (preserve ``NaN``).
   * - ``--shared-by-all``
     - Use complete deletion (keep only sites valid across all sequences).
       Default is pairwise deletion.
   * - ``--dedup``
     - Deduplicate identical aligned sequences before tree building/refinement
       and re-attach duplicates at the end as balanced zero-length binary
       subtrees (exact under BME; alignment inputs only).

Tree Reconstruction & Refinement
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Flag
     - Description
   * - ``--radius INT``
     - Use single-pass streaming Radius-:math:`R` Sparse :math:`\Delta_R` BME
       heuristic (recommended ``10`` or ``12``). Omit for 100% exact
       :math:`\Delta`-Free BME.
   * - ``--nni``
     - Refine tree (or each ``--divide`` subproblem) with :math:`\Delta`-Free
       Exact Balanced NNI (:math:`O(n)` RAM).
   * - ``--spr``
     - Refine tree (or each ``--divide`` subproblem) with Heavy-Light Exact or
       Radius-:math:`r` Balanced SPR (:math:`O(n \log n)` RAM).
   * - ``--spr-radius INT``
     - Maximum topological regraft distance :math:`r` in SPR (e.g., ``8`` or
       ``10``). Omit for unbounded exact SPR.
   * - ``--batch``
     - Apply simultaneous non-overlapping improving moves per round in NNI and
       SPR (Guindon & Gascuel 2003) with a strict ``float64`` rollback guard.
   * - ``--tol FLOAT``
     - Convergence tolerance on strict ``float64`` tree-length decrease
       (default: ``1e-7``).
   * - ``--max-rounds INT``
     - Optional cap on the number of SPR rounds.
   * - ``--keep-neg``
     - Preserve negative estimated branch lengths instead of clamping to
       ``0.0``.

Performance & Precision
^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Flag
     - Description
   * - ``--dtype TYPE``
     - Working floating-point precision: ``float64`` (default) or ``float32``.
   * - ``--threads INT``
     - Maximum number of OpenMP threads (default: all available cores).
   * - ``--materialize-dm``
     - Materialize a dense :math:`n \times n` matrix in RAM before NNI/SPR
       (faster for :math:`n \le 20{,}000` when sufficient RAM is available).
   * - ``-v``, ``--verbose``
     - Print stage timings, tree length, and diagnostics to stderr.
   * - ``--version``
     - Print ``bmel`` version and exit.
