"""Recursive Virtual-Anchor Divide-and-Conquer BME (:math:`O(N \\log N)` time, :math:`O(N)` RAM).

Builds a backbone tree on up to ``max_size`` taxa (or uses a user-supplied
backbone at the top level), places all remaining taxa onto backbone edges using
exact fixed-backbone BME placement (:func:`~bmel.place`), and recursively
solves each non-empty edge cluster by augmenting it with two **virtual anchor
taxa** :math:`(V = e^U, U = e^L)` whose exact distances to every cluster taxon
are already computed during placement.

Splicing each local subtree back onto its backbone edge with exact radial
corrections recovers **both topology and branch lengths 100% exactly on
additive trees** across arbitrary recursion depths while keeping time
complexity :math:`O(N \\log N)` and working memory strictly :math:`O(N)`.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ._bme_bnni import _bnni_dfree
from ._bme_bspr import _bspr_dfree
from ._bme_dfree import _bme_dfree, _compute_tree_ad2
from ._bme_radius_r import _bme_radius_r
from ._c_bme_dfree import get_num_threads
from ._fuse import _fuse_topologies
from ._lazy_dm import LazyDistanceMatrix
from ._place import _extract_backbone_tree, _place_queries_on_backbone
from ._tree import Tree, _expand_dedup_tree

# Hybrid parallelism thresholds for divide-and-conquer edge clusters:
# - Clusters with 2 <= c <= _SMALL_CLUSTER_MAX (and base-case size c + 2 <= max_size)
#   run concurrently across a ThreadPoolExecutor with threads=1 inside each worker
#   (zero OpenMP nesting; Cython kernels release the GIL).
# - Larger or recursive clusters run sequentially with full OpenMP parallelism inside.
_SMALL_CLUSTER_MAX = 500
_MIN_PAR_CLUSTERS = 4


def _has_callable_backend(dm) -> bool:
    """Return True if ``dm`` is or wraps a Python ``'callable'`` backend."""
    cur = dm
    while isinstance(cur, LazyDistanceMatrix):
        b = cur.backend
        if b == "callable":
            return True
        if b == "virtual_anchor":
            cur = cur._state["inner"]
        elif b == "indexed_lazy":
            cur = cur._state["base"]
        else:
            return False
    return False


def _zero_copy_subset(dm_in: LazyDistanceMatrix, idx: np.ndarray) -> LazyDistanceMatrix:
    """Return a zero-copy subset view of ``dm_in`` in :math:`O(|\\text{idx}|)` RAM."""
    cur = dm_in
    cur_idx = np.ascontiguousarray(idx, dtype=np.intp)
    while True:
        b = cur.backend
        if b == "virtual_anchor" and cur_idx.size > 0 and int(cur_idx.min()) >= 2:
            cur = cur._state["inner"]
            cur_idx = cur_idx - 2
        elif b == "indexed_lazy":
            cur_idx = np.ascontiguousarray(cur._state["idx"][cur_idx], dtype=np.intp)
            cur = cur._state["base"]
        elif b in ("dense", "indexed_dense", "condensed", "indexed_condensed"):
            return cur.subset(cur_idx, materialize_limit=0)
        elif b in ("dna", "protein", "features"):
            new_ids = tuple(cur.ids[int(i)] for i in cur_idx)
            return LazyDistanceMatrix(
                None,
                cur.metric,
                ids=new_ids,
                dtype=cur.dtype,
                _backend="indexed_lazy",
                _state={"n": int(cur_idx.shape[0]), "base": cur, "idx": cur_idx},
            )
        else:
            return cur.subset(cur_idx, materialize_limit=0)


def _select_strided_backbone(
    m: int, B: int, has_virtual_anchors: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically select ``B`` evenly-spaced backbone indices from ``0..m-1``.

    Uses zero-RNG integer striding (100% reproducible and phylum-stratified on
    taxonomically sorted inputs):

    * At the root (``has_virtual_anchors=False``), pins root taxon ``0`` and
      strides across ``0..m-1`` via ``(k * (m - 1)) // (B - 1)``.
    * Inside recursive subproblems (``has_virtual_anchors=True``), pins virtual
      anchors ``0`` (V) and ``1`` (U) at backbone positions ``0`` and ``1`` and
      selects ``B - 2`` interior quantiles
      ``2 + ((k + 1) * (m - 2)) // (B - 1)`` from ``2..m-1`` so the subproblem
      is partitioned into ``B - 1`` balanced chunks.
    """
    if has_virtual_anchors:
        c = m - 2
        b_q = B - 2
        q_stride = 2 + ((np.arange(b_q, dtype=np.int64) + 1) * c) // (b_q + 1)
        local_bb = np.empty(B, dtype=np.intp)
        local_bb[0] = 0
        local_bb[1] = 1
        local_bb[2:] = q_stride
    else:
        local_bb = ((np.arange(B, dtype=np.int64) * (m - 1)) // (B - 1)).astype(
            np.intp, copy=False
        )
    is_bb = np.zeros(m, dtype=bool)
    is_bb[local_bb] = True
    local_q = np.flatnonzero(~is_bb).astype(np.intp, copy=False)
    return local_bb, local_q


def _splice_virtual_anchors(
    m: int,
    bb_topo: np.ndarray,
    bb_lens: np.ndarray,
    edge_locals: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float, float]],
    local_bb_pos: np.ndarray,
    local_q_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact :math:`O(m)` Virtual-Anchor splicing of solved edge clusters onto backbone."""
    n_bb = int(bb_topo.shape[0])
    n_tot = 2 * m - 3
    out_topo = np.empty((n_tot, 4), dtype=np.intp)
    out_lens = np.empty(n_tot, dtype=np.float64)
    out_topo[:n_bb] = bb_topo
    out_lens[:n_bb] = bb_lens

    # Remap backbone tip taxa from local 0..B-1 to local_bb_pos[0..B-1]
    # (local_bb_pos[0] == 0 always, so root taxon 0 stays unchanged).
    bb_leaf_mask = out_topo[:n_bb, 0] == 0
    out_topo[:n_bb][bb_leaf_mask, 1] = local_bb_pos[out_topo[:n_bb][bb_leaf_mask, 1]]

    next_slot = n_bb

    ordered_edges = ([0] if 0 in edge_locals else []) + sorted(
        e for e in edge_locals if e != 0
    )

    for e in ordered_edges:
        q_arr, loc_topo, loc_lens, rad_V, rad_U = edge_locals[e]
        n_loc = int(loc_topo.shape[0])

        # Locate the leaf node representing taxon 1 (virtual_U)
        u_leaf = -1
        for v in range(1, n_loc):
            if int(loc_topo[v, 0]) == 0 and int(loc_topo[v, 1]) == 1:
                u_leaf = v
                break
        if u_leaf < 0:
            raise RuntimeError("Virtual anchor U (taxon 1) not found in local tree.")

        if e == 0:
            old0 = next_slot
            next_slot += 1
            old_l = int(out_topo[0, 0])
            old_r = int(out_topo[0, 1])
            out_topo[old0, 0] = old_l
            out_topo[old0, 1] = old_r
            out_topo[old_l, 2] = old0
            out_topo[old_r, 2] = old0

            mapping = np.empty(n_loc, dtype=np.intp)
            mapping[0] = 0
            mapping[u_leaf] = old0
            for v in range(1, n_loc):
                if v != u_leaf:
                    mapping[v] = next_slot
                    next_slot += 1

            for v in range(n_loc):
                if v == u_leaf:
                    continue
                mv = int(mapping[v])
                lft = int(loc_topo[v, 0])
                rgt = int(loc_topo[v, 1])
                if lft == 0:
                    out_topo[mv, 0] = 0
                    out_topo[mv, 1] = int(local_q_pos[int(q_arr[rgt - 2])])
                else:
                    out_topo[mv, 0] = int(mapping[lft])
                    out_topo[mv, 1] = int(mapping[rgt])

                if v == 0:
                    out_topo[mv, 2] = 0
                    out_topo[mv, 3] = 0
                    out_lens[mv] = float(loc_lens[0]) - rad_V
                else:
                    out_topo[mv, 2] = int(mapping[int(loc_topo[v, 2])])
                    out_topo[mv, 3] = int(mapping[int(loc_topo[v, 3])])
                    out_lens[mv] = float(loc_lens[v])

            out_topo[old0, 2] = int(mapping[int(loc_topo[u_leaf, 2])])
            out_topo[old0, 3] = int(mapping[int(loc_topo[u_leaf, 3])])
            out_lens[old0] = float(loc_lens[u_leaf]) - rad_U
        else:
            par_e = int(out_topo[e, 2])
            sib_e = int(out_topo[e, 3])
            side_e = 0 if int(out_topo[par_e, 0]) == e else 1

            mapping = np.empty(n_loc, dtype=np.intp)
            mapping[u_leaf] = e
            for v in range(n_loc):
                if v != u_leaf:
                    mapping[v] = next_slot
                    next_slot += 1

            top_e = int(mapping[0])

            for v in range(n_loc):
                if v == u_leaf:
                    continue
                mv = int(mapping[v])
                lft = int(loc_topo[v, 0])
                rgt = int(loc_topo[v, 1])
                if lft == 0:
                    out_topo[mv, 0] = 0
                    out_topo[mv, 1] = int(local_q_pos[int(q_arr[rgt - 2])])
                else:
                    out_topo[mv, 0] = int(mapping[lft])
                    out_topo[mv, 1] = int(mapping[rgt])

                if v == 0:
                    out_topo[mv, 2] = par_e
                    out_topo[mv, 3] = sib_e
                    out_lens[mv] = float(loc_lens[0]) - rad_V
                else:
                    out_topo[mv, 2] = int(mapping[int(loc_topo[v, 2])])
                    out_topo[mv, 3] = int(mapping[int(loc_topo[v, 3])])
                    out_lens[mv] = float(loc_lens[v])

            out_topo[par_e, side_e] = top_e
            out_topo[sib_e, 3] = top_e

            out_topo[e, 2] = int(mapping[int(loc_topo[u_leaf, 2])])
            out_topo[e, 3] = int(mapping[int(loc_topo[u_leaf, 3])])
            out_lens[e] = float(loc_lens[u_leaf]) - rad_U

    return out_topo, out_lens


def _remap_topology_taxa(
    topo: np.ndarray,
    lens: np.ndarray,
    perm: np.ndarray,
    orig_ids: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Remap taxa ``perm[0..m-1]`` back to ``0..m-1`` and re-root at taxon ``0`` in :math:`O(m)` time.

    Rotates only the :math:`O(\\text{depth})` spine between the old root and
    global taxon ``0`` directly on the flattened ``(2m - 3, 4)`` array—avoiding
    Newick serialization overhead and preserving branch lengths bit-for-bit.
    """
    out_topo = topo.copy()
    out_lens = lens.copy()
    n = int(out_topo.shape[0])

    # Vectorized leaf taxon remap (row 0 is always internal for m >= 3)
    leaf_mask = out_topo[:, 0] == 0
    out_topo[leaf_mask, 1] = perm[out_topo[leaf_mask, 1]]
    old_root_tax = int(perm[0])

    if old_root_tax == 0:
        return out_topo, out_lens

    # Locate the unique leaf node representing global taxon 0
    u0 = -1
    for u in range(1, n):
        if int(out_topo[u, 0]) == 0 and int(out_topo[u, 1]) == 0:
            u0 = u
            break
    if u0 < 0:
        raise RuntimeError("Global root taxon 0 not found while remapping topology.")

    # Collect spine [s_0=u0, s_1, ..., s_k=0]
    spine = [u0]
    cur = int(out_topo[u0, 2])
    while cur != 0:
        spine.append(cur)
        cur = int(out_topo[cur, 2])
    spine.append(0)
    k = len(spine) - 1

    if k == 1:
        # u0 is already a direct child of node 0: swap root leaf 0 <-> old_root_tax
        l_u0 = out_lens[u0]
        l_0 = out_lens[0]
        out_topo[u0, 1] = old_root_tax
        out_lens[u0] = l_0
        out_lens[0] = l_u0
        return out_topo, out_lens

    # Save off-spine siblings and spine edge lengths before mutating
    sibs = [int(out_topo[spine[j], 3]) for j in range(k)]
    edge_lens = [out_lens[spine[j]] for j in range(k + 1)]

    # Swap slot IDs 0 <-> s_1 so s_1 (adjacent to taxon 0) resides in slot 0
    s1 = spine[1]
    slots = [0] + [spine[j] for j in range(2, k)] + [s1]  # slots[j - 1] = slot(j) for j=1..k

    # j = 1: new root internal node in slot 0
    c0 = sibs[0]
    c1 = slots[1]
    out_topo[0, 0] = c0
    out_topo[0, 1] = c1
    out_topo[0, 2] = 0
    out_topo[0, 3] = 0
    out_lens[0] = edge_lens[0]
    out_topo[c0, 2] = 0
    out_topo[c0, 3] = c1

    # j = 2 .. k - 1: interior spine nodes
    for j in range(2, k):
        v = slots[j - 1]
        c0 = sibs[j - 1]
        c1 = slots[j]
        par_v = slots[j - 2]
        sib_v = sibs[j - 2]
        out_topo[v, 0] = c0
        out_topo[v, 1] = c1
        out_topo[v, 2] = par_v
        out_topo[v, 3] = sib_v
        out_lens[v] = edge_lens[j - 1]
        out_topo[c0, 2] = v
        out_topo[c0, 3] = c1

    # j = k: old root internal node (now in slot s1)
    vk = slots[k - 1]
    ck = sibs[k - 1]
    out_topo[vk, 0] = ck
    out_topo[vk, 1] = u0
    out_topo[vk, 2] = slots[k - 2]
    out_topo[vk, 3] = sibs[k - 2]
    out_lens[vk] = edge_lens[k - 1]
    out_topo[ck, 2] = vk
    out_topo[ck, 3] = u0

    # Repurpose leaf u0 to represent old_root_tax
    out_topo[u0, 0] = 0
    out_topo[u0, 1] = old_root_tax
    out_topo[u0, 2] = vk
    out_topo[u0, 3] = ck
    out_lens[u0] = edge_lens[k]

    return out_topo, out_lens


def _build_and_refine_base(
    dm_in: np.ndarray | LazyDistanceMatrix,
    *,
    radius: int | None,
    do_nni: bool,
    do_spr: bool,
    batch: bool,
    spr_radius: int | None,
    tol: float,
    threads: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a single-level BME tree on ``dm_in`` and apply optional NNI/SPR refinement."""
    par_arg: bool | int = False if threads == 1 else 500
    if radius is None:
        topo, lens = _bme_dfree(dm_in, parallel=par_arg, threads=threads)
    else:
        topo, lens = _bme_radius_r(
            dm_in, radius=int(radius), parallel=par_arg, threads=threads
        )

    if do_nni:
        topo, lens = _bnni_dfree(
            dm_in, topo, lens=lens, tol=tol, batch=batch, parallel=par_arg, threads=threads
        )
    if do_spr:
        topo, lens = _bspr_dfree(
            dm_in,
            topo,
            lens=lens,
            max_dist=spr_radius,
            tol=tol,
            batch=batch,
            parallel=par_arg,
            threads=threads,
        )
    return topo, lens


def _dnc_recursive(
    dm_in: np.ndarray | LazyDistanceMatrix,
    *,
    max_size: int,
    backbone_topo: np.ndarray | None,
    do_nni: bool,
    do_spr: bool,
    radius: int | None,
    batch: bool,
    spr_radius: int | None,
    tol: float,
    threads: int | None,
    depth: int,
    stats: dict,
    active_perm: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative-stack Virtual-Anchor Divide-and-Conquer BME core.

    Uses an explicit work stack (immune to Python ``RecursionError`` even on
    pathological caterpillar/comb trees) and zero-copy subset views across
    recursion levels so peak memory remains :math:`O(N)`.
    """
    root_frame = {
        "phase": 0,
        "dm_in": dm_in,
        "backbone_topo": backbone_topo,
        "depth": depth,
        "active_perm": active_perm,
        "has_virtual_anchors": False,
        "parent": None,
        "parent_edge_info": None,
    }
    work_stack: list[dict] = [root_frame]
    root_result: tuple[np.ndarray, np.ndarray] | None = None

    def _deliver(frame: dict, res_topo: np.ndarray, res_lens: np.ndarray):
        nonlocal root_result
        par = frame["parent"]
        if par is None:
            root_result = (res_topo, res_lens)
        else:
            e, q_arr, rad_V, rad_U = frame["parent_edge_info"]
            par["edge_locals"][e] = (q_arr, res_topo, res_lens, rad_V, rad_U)

    while work_stack:
        frame = work_stack.pop()

        if frame["phase"] == 1:
            out_topo, out_lens = _splice_virtual_anchors(
                frame["m"],
                frame["bb_topo"],
                frame["bb_lens"],
                frame["edge_locals"],
                frame["local_bb_pos"],
                frame["local_q_pos"],
            )
            _deliver(frame, out_topo, out_lens)
            continue

        cur_dm = frame["dm_in"]
        cur_bb_topo = frame["backbone_topo"]
        cur_depth = frame["depth"]
        cur_perm = frame["active_perm"]
        has_va = frame["has_virtual_anchors"]
        # Release dm_in reference from frame early so ancestor buffers can be freed
        frame["dm_in"] = None

        is_lazy = isinstance(cur_dm, LazyDistanceMatrix)
        if is_lazy and cur_dm.is_dense:
            cur_dm = cur_dm._state["data"]
            is_lazy = False

        m = (
            int(cur_perm.shape[0])
            if cur_perm is not None
            else (len(cur_dm) if is_lazy else int(cur_dm.shape[0]))
        )
        stats["max_depth"] = max(stats["max_depth"], cur_depth)
        stats["n_subproblems"] += 1

        # Cap temporary dense subproblem materialization at <= 1 GiB when
        # multi-round refinement (NNI/SPR) is enabled, and <= 4096 otherwise.
        if do_nni or do_spr:
            item_b = int(cur_dm.dtype.itemsize)
            dense_limit = max(4096, math.isqrt((1024 * 1024 * 1024) // max(1, item_b)))
        else:
            dense_limit = 4096

        # Base case
        if cur_bb_topo is None and m <= max_size:
            if cur_perm is not None:
                if is_lazy:
                    dm_sub = cur_dm.subset(cur_perm)
                    if m <= dense_limit:
                        dm_sub = dm_sub.to_dense(threads=threads)
                else:
                    dm_sub = np.ascontiguousarray(cur_dm[np.ix_(cur_perm, cur_perm)])
            elif is_lazy and m <= dense_limit:
                dm_sub = cur_dm.to_dense(threads=threads)
            else:
                dm_sub = cur_dm
            res_t, res_l = _build_and_refine_base(
                dm_sub,
                radius=radius,
                do_nni=do_nni,
                do_spr=do_spr,
                batch=batch,
                spr_radius=spr_radius,
                tol=tol,
                threads=threads,
            )
            del dm_sub
            _deliver(frame, res_t, res_l)
            continue

        # Step 1: Build or accept backbone (strided integer selection per D-005 when no user backbone)
        if cur_bb_topo is not None:
            n_bb = int(cur_bb_topo.shape[0])
            B = (n_bb + 3) // 2
            bb_topo = cur_bb_topo.copy()
            local_bb_pos = np.arange(B, dtype=np.intp)
            local_q_pos = np.arange(B, m, dtype=np.intp)
            bb_indices = cur_perm[local_bb_pos] if cur_perm is not None else local_bb_pos
            if is_lazy:
                col_dm = cur_dm.subset(bb_indices)
                dm_bb = col_dm.to_dense(threads=threads) if B <= 4096 else col_dm
            else:
                col_dm = None
                dm_bb = np.ascontiguousarray(cur_dm[np.ix_(bb_indices, bb_indices)])
        else:
            B = min(max_size, m)
            n_bb = 2 * B - 3
            local_bb_pos, local_q_pos = _select_strided_backbone(m, B, has_va)
            bb_indices = cur_perm[local_bb_pos] if cur_perm is not None else local_bb_pos
            if is_lazy:
                col_dm = cur_dm.subset(bb_indices)
                dm_bb = col_dm.to_dense(threads=threads) if B <= dense_limit else col_dm
            else:
                col_dm = None
                dm_bb = np.ascontiguousarray(cur_dm[np.ix_(bb_indices, bb_indices)])
            bb_topo, _ = _build_and_refine_base(
                dm_bb,
                radius=radius,
                do_nni=do_nni,
                do_spr=do_spr,
                batch=batch,
                spr_radius=spr_radius,
                tol=tol,
                threads=threads,
            )

        # Step 2: Exact backbone ad2 & balanced lengths
        bb_ad2, bb_lens, bb_L, bb_order, _, _ = _compute_tree_ad2(
            dm_bb, bb_topo, parallel=500, threads=threads
        )
        # Release temporary dense backbone matrix before placement & child recursion
        del dm_bb
        if not math.isfinite(bb_L) or not np.all(np.isfinite(bb_lens)):
            raise ValueError(
                "Non-finite (NaN or Inf) distance encountered in backbone distance matrix. "
                "For alignments with zero-overlap or saturated pairs, pass `max_dist`."
            )

        Q = m - B
        if Q == 0:
            _deliver(frame, bb_topo, bb_lens)
            continue

        # Step 3: Exact fixed-backbone placement of remaining Q queries (zero full-N copy!)
        q_global = cur_perm[local_q_pos] if cur_perm is not None else local_q_pos
        edges, _, _, _, d_low, d_up = _place_queries_on_backbone(
            bb_topo,
            bb_ad2,
            bb_order,
            cur_dm,
            B,
            Q,
            query_indices=q_global,
            bb_indices=bb_indices,
            col_dm=col_dm,
            parallel=500,
            threads=threads,
        )

        # Group query offsets (0..Q-1) by backbone edge
        edge_groups: dict[int, list[int]] = {}
        for qi in range(Q):
            e = int(edges[qi])
            edge_groups.setdefault(e, []).append(qi)

        # Degenerate zero-distance star safeguard: when every query is at exact
        # zero distance from the backbone (100% tied across all n_bb edges),
        # distribute queries evenly across backbone edges (mathematically exact
        # zero-length star, avoiding O(N/B) depth blowup).
        if (
            len(edge_groups) == 1
            and Q > max_size
            and n_bb > 1
            and float(np.max(np.abs(bb_ad2))) == 0.0
            and float(np.max(np.abs(d_low))) == 0.0
            and float(np.max(np.abs(d_up))) == 0.0
        ):
            edge_groups = {}
            for qi in range(Q):
                edge_groups.setdefault(qi % n_bb, []).append(qi)

        # Step 4: Solve each non-empty edge cluster with Virtual Anchors (0=V=e^U, 1=U=e^L)
        edge_locals: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, float, float]
        ] = {}
        small_jobs: list[
            tuple[int, np.ndarray, float, float, float, np.ndarray, np.ndarray]
        ] = []
        large_jobs: list[
            tuple[int, np.ndarray, float, float, float, np.ndarray, np.ndarray]
        ] = []

        for e, q_list in edge_groups.items():
            q_arr = np.asarray(q_list, dtype=np.intp)
            c = int(q_arr.shape[0])

            if e == 0:
                l0 = int(bb_topo[0, 0])
                r0 = int(bb_topo[0, 1])
                d_uv = 0.5 * (float(bb_ad2[1, l0]) + float(bb_ad2[1, r0]))
                rad_U = 0.5 * float(bb_ad2[0, l0])
                rad_V = 0.0
            else:
                d_uv = 0.5 * (float(bb_ad2[0, e]) + float(bb_ad2[1, e]))
                le = int(bb_topo[e, 0])
                rad_U = 0.0 if le == 0 else 0.5 * float(bb_ad2[0, le])
                sib_e = int(bb_topo[e, 3])
                rad_V = 0.5 * float(bb_ad2[1, sib_e])

            dv_q = d_up[q_arr]
            du_q = d_low[q_arr]

            if c == 1:
                loc_topo = np.array(
                    [[1, 2, 0, 0], [0, 1, 0, 2], [0, 2, 0, 1]], dtype=np.intp
                )
                dv0 = float(dv_q[0])
                du0 = float(du_q[0])
                loc_lens = np.array(
                    [
                        0.5 * (d_uv + dv0 - du0),
                        0.5 * (d_uv + du0 - dv0),
                        0.5 * (dv0 + du0 - d_uv),
                    ],
                    dtype=np.float64,
                )
                stats["n_subproblems"] += 1
                edge_locals[e] = (q_arr, loc_topo, loc_lens, rad_V, rad_U)
            elif c <= _SMALL_CLUSTER_MAX and c + 2 <= max_size:
                small_jobs.append((e, q_arr, d_uv, rad_V, rad_U, dv_q, du_q))
            else:
                large_jobs.append((e, q_arr, d_uv, rad_V, rad_U, dv_q, du_q))

        dt = cur_dm.dtype

        def _solve_small_job(job, _cur_dm=cur_dm, _is_lazy=is_lazy, _q_global=q_global, _dt=dt):
            e_j, q_arr_j, d_uv_j, rad_V_j, rad_U_j, dv_q_j, du_q_j = job
            c_j = int(q_arr_j.shape[0])
            q_taxa_j = _q_global[q_arr_j]
            dm_loc_j = np.zeros((c_j + 2, c_j + 2), dtype=_dt)
            dm_loc_j[0, 1] = dm_loc_j[1, 0] = _dt.type(d_uv_j)
            dm_loc_j[0, 2:] = dm_loc_j[2:, 0] = dv_q_j.astype(_dt, copy=False)
            dm_loc_j[1, 2:] = dm_loc_j[2:, 1] = du_q_j.astype(_dt, copy=False)
            if not _is_lazy:
                dm_loc_j[2:, 2:] = _cur_dm[np.ix_(q_taxa_j, q_taxa_j)]
            else:
                sub_inner_j = _cur_dm.subset(q_taxa_j)
                dm_loc_j[2:, 2:] = sub_inner_j.to_dense(threads=1)
            loc_topo_j, loc_lens_j = _build_and_refine_base(
                dm_loc_j,
                radius=radius,
                do_nni=do_nni,
                do_spr=do_spr,
                batch=batch,
                spr_radius=spr_radius,
                tol=tol,
                threads=1,
            )
            return e_j, q_arr_j, loc_topo_j, loc_lens_j, rad_V_j, rad_U_j

        if small_jobs:
            max_t = get_num_threads()
            avail_t = max_t if threads is None else min(int(threads), max_t)
            thread_safe_dm = not _has_callable_backend(cur_dm)
            if avail_t > 1 and len(small_jobs) >= _MIN_PAR_CLUSTERS and thread_safe_dm:
                small_jobs.sort(key=lambda j: int(j[1].shape[0]), reverse=True)
                n_workers = min(avail_t, len(small_jobs))
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    for e_j, q_arr_j, loc_topo_j, loc_lens_j, rad_V_j, rad_U_j in pool.map(
                        _solve_small_job, small_jobs
                    ):
                        edge_locals[e_j] = (q_arr_j, loc_topo_j, loc_lens_j, rad_V_j, rad_U_j)
            else:
                for job in small_jobs:
                    e_j, q_arr_j, loc_topo_j, loc_lens_j, rad_V_j, rad_U_j = _solve_small_job(job)
                    edge_locals[e_j] = (q_arr_j, loc_topo_j, loc_lens_j, rad_V_j, rad_U_j)
            stats["n_subproblems"] += len(small_jobs)
            stats["max_depth"] = max(stats["max_depth"], cur_depth + 1)

        if not large_jobs:
            out_topo, out_lens = _splice_virtual_anchors(
                m, bb_topo, bb_lens, edge_locals, local_bb_pos, local_q_pos
            )
            _deliver(frame, out_topo, out_lens)
            continue

        # Push splice continuation frame first, then child frames on top (LIFO)
        frame["phase"] = 1
        frame["m"] = m
        frame["bb_topo"] = bb_topo
        frame["bb_lens"] = bb_lens
        frame["edge_locals"] = edge_locals
        frame["local_bb_pos"] = local_bb_pos
        frame["local_q_pos"] = local_q_pos
        work_stack.append(frame)

        base_lazy_for_dense = (
            LazyDistanceMatrix.from_dense(cur_dm) if not is_lazy else None
        )
        for e, q_arr, d_uv, rad_V, rad_U, dv_q, du_q in reversed(large_jobs):
            c = int(q_arr.shape[0])
            q_taxa = q_global[q_arr]
            if c + 2 <= max_size and c + 2 <= 2048:
                dm_loc = np.zeros((c + 2, c + 2), dtype=dt)
                dm_loc[0, 1] = dm_loc[1, 0] = dt.type(d_uv)
                dm_loc[0, 2:] = dm_loc[2:, 0] = dv_q.astype(dt, copy=False)
                dm_loc[1, 2:] = dm_loc[2:, 1] = du_q.astype(dt, copy=False)
                if not is_lazy:
                    dm_loc[2:, 2:] = cur_dm[np.ix_(q_taxa, q_taxa)]
                else:
                    sub_inner = cur_dm.subset(q_taxa)
                    dm_loc[2:, 2:] = sub_inner.to_dense(threads=threads)
            else:
                # Strictly O(c) zero-copy subset + virtual-anchor wrapper
                if not is_lazy:
                    sub_inner = base_lazy_for_dense.subset(q_taxa, materialize_limit=0)
                else:
                    sub_inner = _zero_copy_subset(cur_dm, q_taxa)
                dm_loc = LazyDistanceMatrix.from_virtual_anchors(
                    sub_inner, d_uv, dv_q, du_q
                )

            work_stack.append(
                {
                    "phase": 0,
                    "dm_in": dm_loc,
                    "backbone_topo": None,
                    "depth": cur_depth + 1,
                    "active_perm": None,
                    "has_virtual_anchors": True,
                    "parent": frame,
                    "parent_edge_info": (e, q_arr, rad_V, rad_U),
                }
            )

    assert root_result is not None
    return root_result


def dnc(
    dm,
    *,
    max_size: int = 10000,
    backbone=None,
    nni: bool = False,
    spr: bool = False,
    radius: int | None = None,
    batch: bool = True,
    spr_radius: int | None = 8,
    starts: int = 0,
    fuse: bool = False,
    seed: int | None = None,
    dedup: bool = False,
    tol: float = 1e-7,
    neg_as_zero: bool = True,
    dtype=np.float64,
    threads: int | None = None,
    return_stats: bool = False,
):
    """Recursive Virtual-Anchor Divide-and-Conquer BME (:math:`O(N \\log N)` time, :math:`O(N)` RAM).

    Scales BME tree reconstruction to ultra-large datasets (millions of taxa)
    by recursively building a backbone tree of up to ``max_size`` taxa (or
    starting from a user-supplied ``backbone`` at level 0), placing all
    remaining taxa onto backbone edges via exact fixed-backbone BME placement,
    recursively reconstructing each edge cluster with two exact virtual anchor
    taxa :math:`(e^U, e^L)`, and splicing with exact radial-corrected branch
    lengths.

    Parameters
    ----------
    dm : ndarray, (ndarray, ids), LazyDistanceMatrix, skbio.DistanceMatrix, or Path
        Input pairwise distance matrix or matrix-free distance provider.
    max_size : int, default=10000
        Maximum subproblem size (``>= 4``) solved directly before recursing.
    backbone : Tree, skbio.TreeNode, str, or Path, optional
        Optional initial backbone tree used at the top recursion level (must
        contain a subset of at least 3 taxa from ``dm``).
    nni : bool, default=False
        If True, refine each subproblem tree with :math:`\\Delta`-Free Exact
        Balanced NNI at every recursion level.
    spr : bool, default=False
        If True, refine each subproblem tree with Heavy-Light Balanced SPR at
        every recursion level (runs after NNI if ``nni=True``).
    radius : int, optional
        Optional Radius-:math:`R` sparse :math:`\\Delta_R` heuristic for base
        BME subproblems (``None`` uses 100% exact :math:`\\Delta`-Free BME).
    batch : bool, default=True
        Use simultaneous non-overlapping move rounds when ``nni=True`` or
        ``spr=True``.
    spr_radius : int, optional, default=8
        Maximum topological regraft radius when ``spr=True`` (``None`` for
        unbounded exact SPR).
    starts : int, default=0
        Number of independent randomly shuffled taxon-order starts. ``0``
        (default) uses deterministic evenly-spaced integer striding across
        the input order at every recursion level (zero RNG, 100% reproducible,
        and phylum-stratified on taxonomically sorted inputs); ``k >= 1``
        activates a single global RNG controlled by ``seed`` to run ``k``
        randomly shuffled starts and returns the shortest tree (or fuses
        them when ``fuse=True``).
    fuse : bool, default=False
        If True (with ``starts >= 2``), combine the ``starts`` candidate trees
        via exact BME Tree-Fusing (:func:`~bmel.fuse`).
    seed : int, optional
        Random seed for taxon-order shuffling when ``starts >= 1``.
    dedup : bool, default=False
        If True, deduplicate identical raw-data taxa (sequence alignments or
        feature matrices in :class:`~bmel.LazyDistanceMatrix`) before running
        divide-and-conquer and re-attach duplicates as balanced zero-length
        binary subtrees at the end. Not supported for distance matrices or
        with ``backbone``.
    tol : float, default=1e-7
        Convergence tolerance for NNI/SPR refinement and tree fusing.
    neg_as_zero : bool, default=True
        Clamp negative branch lengths to ``0.0`` in the returned tree.
    dtype : numpy dtype, default=np.float64
        Working precision when reading a PHYLIP file from disk.
    threads : int, optional
        Maximum number of OpenMP threads.
    return_stats : bool, default=False
        If True, return ``(tree, stats)``.

    Returns
    -------
    tree : Tree
        Reconstructed unrooted phylogenetic tree.
    stats : dict, optional
        Returned only when ``return_stats=True``.

    Notes
    -----
    **Branch-length semantics and complexity:** To preserve strict
    :math:`O(N \\log N)` time and :math:`O(N)` memory, single-start ``dnc``
    retains the locally spliced, radial-corrected branch lengths (leaving
    untouched backbone edges at their backbone balanced lengths) rather than
    recomputing global balanced branch lengths across all :math:`N` taxa.
    These spliced branch lengths are **100% exact on additive trees** across
    arbitrary recursion depths and serve as fast local approximations on
    non-additive (noisy) distance matrices.

    Computing exact global Pauplin balanced branch lengths requires an
    :math:`O(N^2)` pass over the full tree. Consequently:

    - Single-start ``dnc`` (``starts=0`` or ``starts=1``) stays strictly
      :math:`O(N \\log N)`.
    - Multi-start without fusing (``starts >= 2, fuse=False``) stays
      :math:`O(N \\log N)` and selects among candidate starts using their
      spliced total lengths.
    - Multi-start with fusing (``starts >= 2, fuse=True``) invokes global
      :math:`O(N^2)` Pauplin scoring inside :func:`~bmel.fuse` and returns
      exact global balanced branch lengths.

    See Also
    --------
    bme : Direct :math:`\\Delta`-Free Exact BME (with optional ``backbone`` and ``starts``).
    place : Exact fixed-backbone BME phylogenetic placement.
    fuse : Exact BME Tree-Fusing.

    Examples
    --------
    >>> import numpy as np
    >>> import bmel
    >>> dm = np.array([
    ...     [0.0, 0.2, 0.5, 0.5, 0.8, 0.8],
    ...     [0.2, 0.0, 0.5, 0.5, 0.8, 0.8],
    ...     [0.5, 0.5, 0.0, 0.2, 0.7, 0.7],
    ...     [0.5, 0.5, 0.2, 0.0, 0.7, 0.7],
    ...     [0.8, 0.8, 0.7, 0.7, 0.0, 0.2],
    ...     [0.8, 0.8, 0.7, 0.7, 0.2, 0.0],
    ... ])
    >>> tree = bmel.dnc((dm, ["a", "b", "c", "d", "e", "f"]), max_size=4, nni=True)
    >>> tree.n_taxa
    6
    """
    from ._api import _coerce_dm_input

    max_size_i = int(max_size)
    if max_size_i < 4:
        raise ValueError("`max_size` must be at least 4.")
    do_nni = bool(nni)
    do_spr = bool(spr)
    starts_i = int(starts)
    if starts_i < 0:
        raise ValueError("`starts` must be >= 0.")
    if threads is not None and int(threads) < 1:
        raise ValueError(f"`threads` must be a positive integer, got {threads!r}.")

    if dedup:
        if backbone is not None:
            raise ValueError("`dedup=True` cannot be combined with `backbone`.")
        if not isinstance(dm, LazyDistanceMatrix):
            raise ValueError(
                "`dedup=True` is supported for raw-data `LazyDistanceMatrix` inputs "
                "(alignments or feature matrices), not distance matrices."
            )
        unique_dm, groups = dm.deduplicate(threads=threads)
        if len(groups) < 3:
            tree_obj = _expand_dedup_tree(
                None, dm.ids, groups, unique_dm=unique_dm, neg_as_zero=neg_as_zero
            )
            if return_stats:
                return tree_obj, {
                    "max_depth": 0,
                    "n_subproblems": 0,
                    "starts": starts_i,
                    "fused": False,
                    "n_unique": len(groups),
                    "n_duplicates": len(dm) - len(groups),
                }
            return tree_obj
        res_u = dnc(
            unique_dm,
            max_size=max_size_i,
            backbone=None,
            nni=do_nni,
            spr=do_spr,
            radius=radius,
            batch=batch,
            spr_radius=spr_radius,
            starts=starts_i,
            fuse=fuse,
            seed=seed,
            dedup=False,
            tol=tol,
            neg_as_zero=neg_as_zero,
            dtype=dtype,
            threads=threads,
            return_stats=return_stats,
        )
        if return_stats:
            tree_u, st_u = res_u
            st_u = dict(st_u)
            st_u["n_unique"] = len(groups)
            st_u["n_duplicates"] = len(dm) - len(groups)
            return _expand_dedup_tree(
                tree_u, dm.ids, groups, neg_as_zero=neg_as_zero
            ), st_u
        return _expand_dedup_tree(res_u, dm.ids, groups, neg_as_zero=neg_as_zero)

    dm_in, ids, _ = _coerce_dm_input(dm, dtype=dtype, allow_phylip_stream=False)
    m = len(ids)
    if m < 3:
        raise ValueError("Distance matrix must contain at least 3 taxa.")

    bb_topo = None
    bb_idx = None
    q_idx = None
    if backbone is not None:
        bb_topo, bb_ids = _extract_backbone_tree(backbone)
        B = len(bb_ids)
        if B < 3:
            raise ValueError("Backbone tree must contain at least 3 taxa.")
        if len(set(bb_ids)) != B:
            raise ValueError("Backbone tree contains duplicate taxon IDs.")
        id_to_idx = {tid: idx for idx, tid in enumerate(ids)}
        if len(id_to_idx) != len(ids):
            raise ValueError("Distance matrix contains duplicate taxon IDs.")
        missing = [tid for tid in bb_ids if tid not in id_to_idx]
        if missing:
            raise ValueError(
                f"Backbone taxon {missing[0]!r} not found in distance matrix."
            )
        bb_set = set(bb_ids)
        bb_idx = np.array([id_to_idx[tid] for tid in bb_ids], dtype=np.intp)
        q_idx = np.array(
            [idx for idx, tid in enumerate(ids) if tid not in bb_set], dtype=np.intp
        )

    ident = np.arange(m, dtype=np.intp)

    def _run_one(perm: np.ndarray | None):
        st = {"max_depth": 0, "n_subproblems": 0}
        if perm is None and bb_idx is not None:
            perm = np.concatenate([bb_idx, q_idx])

        is_ident = perm is None or np.array_equal(perm, ident)
        t_raw, l_raw = _dnc_recursive(
            dm_in,
            max_size=max_size_i,
            backbone_topo=bb_topo,
            do_nni=do_nni,
            do_spr=do_spr,
            radius=radius,
            batch=batch,
            spr_radius=spr_radius,
            tol=tol,
            threads=threads,
            depth=0,
            stats=st,
            active_perm=None if is_ident else perm,
        )
        if not is_ident:
            t_raw, l_raw = _remap_topology_taxa(t_raw, l_raw, perm, ids)
        return t_raw, l_raw, st

    if starts_i == 0:
        topo, lens, run_stats = _run_one(None)
        run_stats["starts"] = 0
        run_stats["fused"] = False
    else:
        rng = np.random.default_rng(seed)
        topos: list[np.ndarray] = []
        lens_list: list[np.ndarray] = []
        sub_stats: list[dict] = []
        for _ in range(starts_i):
            if bb_idx is not None:
                q_perm = rng.permutation(q_idx)
                perm = np.concatenate([bb_idx, q_perm])
            else:
                perm = rng.permutation(m).astype(np.intp)
            t_k, l_k, st_k = _run_one(perm)
            topos.append(t_k)
            lens_list.append(l_k)
            sub_stats.append(st_k)

        if starts_i == 1:
            topo, lens = topos[0], lens_list[0]
            run_stats = dict(sub_stats[0])
            run_stats["starts"] = 1
            run_stats["fused"] = False
        elif fuse:
            topo, lens, fuse_stats = _fuse_topologies(
                topos, dm_in, tol=tol, parallel=500, threads=threads
            )
            run_stats = {
                "max_depth": max(s["max_depth"] for s in sub_stats),
                "n_subproblems": sum(s["n_subproblems"] for s in sub_stats),
                "starts": starts_i,
                "fused": True,
                "fuse_stats": fuse_stats,
            }
        else:
            lengths_f64 = [float(l_k.sum(dtype=np.float64)) for l_k in lens_list]
            best_i = int(np.argmin(lengths_f64))
            topo, lens = topos[best_i], lens_list[best_i]
            run_stats = {
                "max_depth": max(s["max_depth"] for s in sub_stats),
                "n_subproblems": sum(s["n_subproblems"] for s in sub_stats),
                "starts": starts_i,
                "fused": False,
                "start_lengths": lengths_f64,
                "best_start": best_i,
            }

    if neg_as_zero:
        lens = lens.copy()
        lens[lens < 0.0] = 0.0

    tree_obj = Tree(topo, ids, lens)
    if return_stats:
        return tree_obj, run_stats
    return tree_obj
