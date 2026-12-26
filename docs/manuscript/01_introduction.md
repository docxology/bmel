# Introduction

Classical BME implementations materialize an O(n^2) average subtree-distance
matrix (adm / Δ), which dominates memory at tens of thousands of taxa and
prevents direct operation on sequence alignments without a full pairwise
distance matrix. bmel targets linear-space exact BME operations and
asymptotically faster variants while preserving exact correspondence to the
published algorithms (Pauplin 2000; Desper & Gascuel 2002; Hordijk & Gascuel
2005; Matsen et al. 2012; Goloboff 1999).
