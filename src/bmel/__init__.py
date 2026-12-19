"""bmel: Linear-space Balanced Minimum Evolution (BME) phylogenetics."""

__version__ = "0.4.0"

from ._api import bme, nni, spr
from ._bme_bnni import _bnni_dfree, bnni_dfree
from ._bme_bspr import _bspr_dfree, bspr_dfree
from ._bme_dfree import _bme_dfree, bme_dfree
from ._bme_radius_r import _bme_radius_r, bme_radius_r, iter_phylip_lower_rows
from ._dnc import dnc
from ._fuse import fuse
from ._io import (
    detect_input_format,
    read_newick,
    read_phylip_dm,
    read_phylip_msa,
    write_newick,
    write_phylip_dm,
)
from ._lazy_dm import LazyDistanceMatrix, align_dists
from ._place import Placements, place
from ._tree import Tree

__all__ = [  # noqa: RUF022
    "__version__",
    # High-level standalone public API
    "Tree",
    "Placements",
    "bme",
    "nni",
    "spr",
    "place",
    "fuse",
    "dnc",
    "LazyDistanceMatrix",
    "align_dists",
    # Native zero-dependency I/O
    "read_newick",
    "write_newick",
    "read_phylip_dm",
    "write_phylip_dm",
    "read_phylip_msa",
    "iter_phylip_lower_rows",
    "detect_input_format",
    # Low-level / scikit-bio wrapper entry points
    "bme_dfree",
    "_bme_dfree",
    "bme_radius_r",
    "_bme_radius_r",
    "bnni_dfree",
    "_bnni_dfree",
    "bspr_dfree",
    "_bspr_dfree",
]
