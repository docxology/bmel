# API index — bmel

The maintained reference is [`README.md`](README.md) plus Sphinx sources under
`docs/source/` (`api.rst`, `cli.rst`, `algorithms.rst`). Package version 0.4.0.

| Module | Public surface |
| --- | --- |
| `bmel` / `bmel._api` | `bme(dm, ...)`, `nni(tree, dm, ...)`, `spr(tree, dm, ...)` |
| `bmel._bme_dfree`, `_bme_bnni`, `_bme_bspr`, `_bme_radius_r` | Exact Δ-free BME, balanced NNI, balanced SPR, and radius-R variants (`bme_dfree`, `bnni_dfree`, `bspr_dfree`, `bme_radius_r`) |
| `bmel._place` | `place(backbone, dm, ...)` and `Placements` (`.jplace` v3 export, `.graft()`) |
| `bmel._fuse` | `fuse(trees, dm, ...)` exact BME tree fusing |
| `bmel._dnc` | `dnc(dm, max_size=..., nni=..., ...)` virtual-anchor divide-and-conquer |
| `bmel._lazy_dm` | `LazyDistanceMatrix`, `align_dists` matrix-free sequence/feature distances |
| `bmel._io` | `read_newick`, `write_newick`, `read_phylip_dm`, `read_phylip_msa`, `write_phylip_dm`, `detect_input_format` |
| `bmel._tree` | `Tree` |
| `bmel.cli`, `bmel.__main__` | CLI `bmel` flags (`-i`, `-o`, `--radius`, `--nni`, `--spr`, `--batch`, `--starts`, `--fuse`, `--place`, `--divide`, ...) |

See `docs/source/algorithms.rst` for algorithm details and references.
