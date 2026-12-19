API Reference
=============

High-Level Phylogenetic Workflows
---------------------------------

.. autofunction:: bmel.bme

.. autofunction:: bmel.nni

.. autofunction:: bmel.spr

.. autofunction:: bmel.place

.. autofunction:: bmel.fuse

.. autofunction:: bmel.dnc

Tree & Placement Containers
---------------------------

.. autoclass:: bmel.Tree
   :members:
   :undoc-members:

.. autoclass:: bmel.Placements
   :members:
   :undoc-members:

Matrix-Free Sequence Distances
------------------------------

.. autoclass:: bmel.LazyDistanceMatrix
   :members:
   :undoc-members:

.. autofunction:: bmel.align_dists

Native I/O Functions
--------------------

.. autofunction:: bmel.detect_input_format

.. autofunction:: bmel.read_newick

.. autofunction:: bmel.write_newick

.. autofunction:: bmel.read_phylip_dm

.. autofunction:: bmel.write_phylip_dm

.. autofunction:: bmel.read_phylip_msa

.. autofunction:: bmel.iter_phylip_lower_rows
