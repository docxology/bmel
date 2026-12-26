# Abstract

bmel is a standalone Python/Cython library and Linux command-line tool for
large-scale distance-based phylogenetic inference under the Balanced Minimum
Evolution (BME) criterion. It provides Δ-free exact and radius-R BME tree
construction, exact balanced NNI and SPR refinement, fixed-backbone BME
placement with `.jplace` v3 export, BME tree fusing, virtual-anchor
divide-and-conquer BME, and matrix-free sequence distance computation from
FASTA/PHYLIP alignments, with only NumPy as a required dependency.
