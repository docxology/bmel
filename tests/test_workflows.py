"""Comprehensive tests for v0.4.0 workflows: `place`, `fuse`, `dnc`, `bme(backbone/starts/fuse)`,
`LazyDistanceMatrix.subset`, and new CLI flags.

All core tests run with ZERO dependency on `scikit-bio`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bmel import (
    LazyDistanceMatrix,
    Placements,
    Tree,
    bme,
    dnc,
    fuse,
    place,
    write_phylip_dm,
)
from bmel._bme_dfree import _compute_tree_ad2
from bmel._dnc import _remap_topology_taxa
from bmel._fuse import _hash_and_score_clades
from bmel.cli import main as cli_main


def _make_additive_tree_dm(
    m: int, seed: int = 42, noise: float = 0.0
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Generate a strictly binary Yule tree with positive branch lengths + optional noise."""
    rng = np.random.default_rng(seed)
    adj = {0: [(1, 0.2)], 1: [(0, 0.2)]}
    leaves = [0, 1]
    nxt = 2
    while len(leaves) < m:
        leaf = leaves[int(rng.integers(0, len(leaves)))]
        nbr, w = adj[leaf][0]
        w1 = w * rng.uniform(0.25, 0.75)
        w2 = w - w1
        w3 = rng.uniform(0.05, 0.30)
        adj[nbr] = [(nxt, w1) if u == leaf else (u, d) for u, d in adj[nbr]]
        adj[leaf] = [(nxt, w2)]
        adj[nxt + 1] = [(nxt, w3)]
        adj[nxt] = [(nbr, w1), (leaf, w2), (nxt + 1, w3)]
        leaves.append(nxt + 1)
        nxt += 2
    dm = np.zeros((m, m), dtype=np.float64)
    for i, src in enumerate(leaves):
        dist = {src: 0.0}
        stk = [src]
        while stk:
            u = stk.pop()
            for v, w in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + w
                    stk.append(v)
        for j in range(i + 1, m):
            dm[i, j] = dm[j, i] = dist[leaves[j]]
    if noise > 0.0:
        eps = rng.normal(0.0, noise, size=(m, m))
        eps = 0.5 * (eps + eps.T)
        np.fill_diagonal(eps, 0.0)
        dm = np.maximum(1e-4, dm + eps)
        np.fill_diagonal(dm, 0.0)
    ids = tuple(f"t{i:03d}" for i in range(m))
    return dm, ids


def _patristic_dm(tree: Tree) -> np.ndarray:
    """Compute exact all-pairs patristic distance matrix from a flattened `bmel.Tree`."""
    topo = tree.topology
    lens = tree.lengths
    m = tree.n_taxa
    n = topo.shape[0]
    # Build unrooted adjacency list: nodes 0..n-1 are internal/leaf nodes in topo,
    # node `n` is the root leaf (taxon 0) attached to node 0 via edge length `lens[0]`.
    adj: dict[int, list[tuple[int, float]]] = {u: [] for u in range(n + 1)}
    adj[0].append((n, float(lens[0])))
    adj[n].append((0, float(lens[0])))
    tax_to_node = {0: n}
    for u in range(1, n):
        p = int(topo[u, 2])
        w = float(lens[u])
        adj[u].append((p, w))
        adj[p].append((u, w))
        if int(topo[u, 0]) == 0:
            tax_to_node[int(topo[u, 1])] = u

    assert len(tax_to_node) == m
    out = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        src = tax_to_node[i]
        dist = {src: 0.0}
        stk = [src]
        while stk:
            u = stk.pop()
            du = dist[u]
            for v, w in adj[u]:
                if v not in dist:
                    dist[v] = du + w
                    stk.append(v)
        for j in range(i + 1, m):
            out[i, j] = out[j, i] = dist[tax_to_node[j]]
    return out


def _validate_flattened_tree(tree: Tree):
    """Assert structural integrity of a flattened `(2m - 3, 4)` tree array."""
    topo = tree.topology
    m = tree.n_taxa
    n = 2 * m - 3
    assert topo.shape == (n, 4)
    assert int(topo[0, 2]) == 0 and int(topo[0, 3]) == 0
    seen_taxa = {0}
    for u in range(n):
        lft, rgt, par, sib = (int(topo[u, c]) for c in range(4))
        if lft == 0:
            assert u > 0
            assert 1 <= rgt < m
            seen_taxa.add(rgt)
        else:
            assert 0 < lft < n and 0 < rgt < n and lft != rgt
            assert int(topo[lft, 2]) == u and int(topo[rgt, 2]) == u
            assert int(topo[lft, 3]) == rgt and int(topo[rgt, 3]) == lft
        if u > 0:
            assert 0 <= par < n and 0 < sib < n and sib != u
            assert u in (int(topo[par, 0]), int(topo[par, 1]))
            assert sib in (int(topo[par, 0]), int(topo[par, 1]))
    assert len(seen_taxa) == m


def _brute_force_pauplin(topo: np.ndarray, dm: np.ndarray) -> float:
    """Compute exact Pauplin tree length L(T) = sum_{i<j} 2^{1 - tau_{ij}} d_{ij}."""
    n = topo.shape[0]
    m = (n + 3) // 2
    adj: dict[int, list[int]] = {u: [] for u in range(n + 1)}
    adj[0].append(n)
    adj[n].append(0)
    tax_to_node = {0: n}
    for u in range(1, n):
        p = int(topo[u, 2])
        adj[u].append(p)
        adj[p].append(u)
        if int(topo[u, 0]) == 0:
            tax_to_node[int(topo[u, 1])] = u
    total = 0.0
    for i in range(m):
        src = tax_to_node[i]
        hop = {src: 0}
        stk = [src]
        while stk:
            u = stk.pop()
            for v in adj[u]:
                if v not in hop:
                    hop[v] = hop[u] + 1
                    stk.append(v)
        for j in range(i + 1, m):
            tau = hop[tax_to_node[j]]
            total += (2.0 ** (1 - tau)) * float(dm[i, j])
    return total


# ---------------------------------------------------------------------------
# 1. LazyDistanceMatrix.subset / reorder across ALL backends
# ---------------------------------------------------------------------------


def test_lazy_dm_subset_all_backends():
    rng = np.random.default_rng(7)
    dm, ids = _make_additive_tree_dm(12, seed=7, noise=0.05)
    perm = np.array([5, 0, 9, 2, 11, 4, 1], dtype=np.intp)
    ref = dm[np.ix_(perm, perm)]
    ref_ids = tuple(ids[i] for i in perm)

    # Dense small & indexed_dense (zero-copy)
    for limit in (4096, 0):
        sub = LazyDistanceMatrix.from_dense(dm, ids=ids).subset(perm, materialize_limit=limit)
        assert sub.ids == ref_ids
        np.testing.assert_allclose(sub.to_dense(), ref, rtol=1e-13)
        np.testing.assert_allclose(sub.row_prefix(3, 5), ref[3, :5], rtol=1e-13)
        np.testing.assert_allclose(sub.row_block([1, 4, 6], 5), ref[[1, 4, 6], :5], rtol=1e-13)
        assert sub[2, 5] == pytest.approx(ref[2, 5], rel=1e-13)
        # Nested subset of indexed_dense
        sub2 = sub.subset([4, 0, 2], materialize_limit=limit)
        np.testing.assert_allclose(sub2.to_dense(), ref[np.ix_([4, 0, 2], [4, 0, 2])], rtol=1e-13)

    # Condensed upper & lower
    iu, ju = np.triu_indices(12, 1)
    cond_u = dm[iu, ju]
    il, jl = np.tril_indices(12, -1)
    cond_l = dm[il, jl]
    for arr, layout in ((cond_u, "upper"), (cond_l, "lower")):
        sub = LazyDistanceMatrix.from_condensed(arr, layout=layout, ids=ids).subset(perm)
        assert sub.ids == ref_ids
        np.testing.assert_allclose(sub.to_dense(), ref, rtol=1e-13)
        np.testing.assert_allclose(sub.row_block([0, 3, 6], 4), ref[[0, 3, 6], :4], rtol=1e-13)
        assert sub[1, 6] == pytest.approx(ref[1, 6], rel=1e-13)

    # DNA MSA, protein MSA, features, callable
    bases = np.array(list("ACGT"))
    dna_seqs = ["".join(bases[rng.integers(0, 4, size=80)]) for _ in range(12)]
    ldm_dna = LazyDistanceMatrix.from_msa(dna_seqs, metric="k2p", max_dist=5.0, ids=ids)
    np.testing.assert_allclose(
        ldm_dna.subset(perm).to_dense(), ldm_dna.to_dense()[np.ix_(perm, perm)], rtol=1e-13
    )

    X = rng.normal(size=(12, 16))
    ldm_feat = LazyDistanceMatrix.from_features(X, metric="cosine", ids=ids)
    np.testing.assert_allclose(
        ldm_feat.subset(perm).to_dense(), ldm_feat.to_dense()[np.ix_(perm, perm)], rtol=1e-13
    )

    # Virtual anchor backend + recursive subset
    inner = LazyDistanceMatrix.from_dense(ref[2:, 2:], ids=ref_ids[2:])
    va = LazyDistanceMatrix.from_virtual_anchors(inner, ref[0, 1], ref[0, 2:], ref[1, 2:])
    np.testing.assert_allclose(va.to_dense(), ref, rtol=1e-13)
    np.testing.assert_allclose(va.row_block([0, 1, 3, 5], 6), ref[[0, 1, 3, 5], :6], rtol=1e-13)
    va_sub = va.subset([0, 1, 5, 2, 4])
    np.testing.assert_allclose(va_sub.to_dense(), ref[np.ix_([0, 1, 5, 2, 4], [0, 1, 5, 2, 4])], rtol=1e-13)


def test_lazy_dm_cross_block_all_backends():
    """Verify zero-copy `cross_block` (with & without pre-sliced `col_dm`) across all backends."""
    rng = np.random.default_rng(43)
    dm, ids = _make_additive_tree_dm(14, seed=43, noise=0.06)
    rows = np.array([10, 2, 13, 0, 7], dtype=np.intp)
    cols = np.array([0, 5, 2, 11], dtype=np.intp)  # intentionally overlaps rows at 0 and 2!

    # Dense, indexed_dense, condensed upper & lower
    iu, ju = np.triu_indices(14, 1)
    il, jl = np.tril_indices(14, -1)
    providers = [
        LazyDistanceMatrix.from_dense(dm, ids=ids),
        LazyDistanceMatrix.from_dense(dm, ids=ids).subset(np.arange(14), materialize_limit=0),
        LazyDistanceMatrix.from_condensed(dm[iu, ju], layout="upper", ids=ids),
        LazyDistanceMatrix.from_condensed(dm[il, jl], layout="lower", ids=ids),
    ]
    ref = dm[np.ix_(rows, cols)]
    for prov in providers:
        col_dm = prov.subset(cols)
        np.testing.assert_allclose(prov.cross_block(rows, cols), ref, rtol=1e-13)
        np.testing.assert_allclose(prov.cross_block(rows, cols, col_dm=col_dm, threads=2), ref, rtol=1e-13)

    # DNA, Protein, Features, Callable, Virtual-Anchor
    bases = np.array(list("ACGT"))
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    dna_seqs = ["".join(bases[rng.integers(0, 4, size=90)]) for _ in range(14)]
    prot_seqs = ["".join(aa[rng.integers(0, 20, size=60)]) for _ in range(14)]
    X = rng.normal(size=(14, 12))

    extra = [
        LazyDistanceMatrix.from_msa(dna_seqs, metric="k2p", max_dist=5.0, ids=ids),
        LazyDistanceMatrix.from_msa(prot_seqs, metric="jc20", seqtype="protein", max_dist=20.0, ids=ids),
        LazyDistanceMatrix.from_features(X, metric="cosine", ids=ids),
        LazyDistanceMatrix.from_features(X, metric="euclidean", ids=ids),
        LazyDistanceMatrix(
            X,
            lambda a, b: np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2),
            ids=ids,
        ),
        LazyDistanceMatrix.from_virtual_anchors(
            LazyDistanceMatrix.from_dense(dm[2:, 2:], ids=ids[2:]),
            dm[0, 1], dm[0, 2:], dm[1, 2:],
        ),
    ]
    for prov in extra:
        full = prov.to_dense()
        expected = full[np.ix_(rows, cols)]
        col_dm = prov.subset(cols)
        np.testing.assert_allclose(prov.cross_block(rows, cols, threads=1), expected, rtol=1e-12)
        np.testing.assert_allclose(prov.cross_block(rows, cols, col_dm=col_dm, threads=2), expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# 2. Exact Fixed-Backbone Placement (`bmel.place`, `.to_jplace`, `.graft`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("noise", [0.0, 0.12])
def test_place_matches_bruteforce_oracle(noise: float):
    dm, ids = _make_additive_tree_dm(18, seed=101, noise=noise)
    B = 10
    bb_ids = ids[:B]
    q_ids = ids[B:]
    bb = bme((dm[:B, :B], bb_ids), neg_as_zero=False)
    bb_L = _brute_force_pauplin(bb.topology, dm[:B, :B])

    pl = place(bb, (dm, ids), queries=q_ids, neg_as_zero=False, threads=2)
    assert isinstance(pl, Placements)
    assert len(pl) == len(q_ids)
    assert pl.query_ids == q_ids

    # Brute-force check EVERY query on EVERY backbone edge e in 0..2B-4
    n_bb = 2 * B - 3
    for qi in range(len(q_ids)):
        sub_idx = list(range(B)) + [B + qi]
        sub_dm = dm[np.ix_(sub_idx, sub_idx)]
        best_e = -1
        best_dL = float("inf")
        best_pend = 0.0
        best_dist = 0.0

        # Preorder order of bb for tie-breaking parity
        _, _, _, bb_ord, _, _ = _compute_tree_ad2(dm[:B, :B], bb.topology)
        for e in bb_ord:
            e = int(e)
            # Construct (B+1)-taxon tree with query inserted on edge e
            t_new = np.empty((n_bb + 2, 4), dtype=np.intp)
            t_new[:n_bb] = bb.topology
            lnk = n_bb
            kay = n_bb + 1
            if e == 0:
                lft, rgt = int(t_new[0, 0]), int(t_new[0, 1])
                t_new[lft, 2] = lnk
                t_new[rgt, 2] = lnk
                t_new[0] = [lnk, kay, 0, 0]
                t_new[lnk] = [lft, rgt, 0, kay]
                t_new[kay] = [0, B, 0, lnk]
            else:
                par, sib = int(t_new[e, 2]), int(t_new[e, 3])
                side = 0 if int(t_new[par, 0]) == e else 1
                t_new[par, side] = lnk
                t_new[sib, 3] = lnk
                t_new[e, 2] = lnk
                t_new[e, 3] = kay
                t_new[lnk] = [e, kay, par, sib]
                t_new[kay] = [0, B, lnk, e]

            _, l_new, L_new, _, _, _ = _compute_tree_ad2(sub_dm, t_new)
            dL = L_new - bb_L
            if dL < best_dL - 1e-14:
                best_dL = dL
                best_e = e
                best_pend = float(l_new[kay])
                # Distal segment is `l_new[0]` when e==0 (from taxon 0 to new node 0),
                # else `l_new[e]` (from node e to new parent lnk).
                best_dist = float(l_new[0] if e == 0 else l_new[e])

        assert int(pl.edges[qi]) == best_e
        np.testing.assert_allclose(pl.delta_L[qi], best_dL, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(pl.pendant[qi], best_pend, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(pl.distal[qi], best_dist, rtol=1e-11, atol=1e-12)


def test_place_jplace_and_graft_additive(tmp_path: Path):
    dm, ids = _make_additive_tree_dm(20, seed=31, noise=0.0)
    # Use a shuffled subset as backbone so queries land on many edges (including edge 0!)
    bb_idx = np.array([0, 3, 7, 11, 14, 18], dtype=np.intp)
    bb_ids = tuple(ids[i] for i in bb_idx)
    bb = bme((dm[np.ix_(bb_idx, bb_idx)], bb_ids), neg_as_zero=False)

    pl = place(bb, (dm, ids), neg_as_zero=True, threads=2)
    assert len(pl) == 14

    # Check `.jplace` JSON structure and file output
    jp = pl.to_jplace()
    assert jp["version"] == 3
    assert jp["fields"] == [
        "edge_num", "likelihood", "like_weight_ratio", "distal_length", "pendant_length"
    ]
    assert len(jp["placements"]) == 14
    for e in range(2 * len(bb_ids) - 3):
        assert f"{{{e}}}" in jp["tree"]

    jp_path = tmp_path / "placed.jplace"
    pl.write_jplace(jp_path)
    loaded = json.loads(jp_path.read_text(encoding="utf-8"))
    assert loaded["version"] == 3 and len(loaded["placements"]) == 14

    # Check `.graft()` produces a valid binary tree on all 20 taxa
    grafted = pl.graft(neg_as_zero=True)
    _validate_flattened_tree(grafted)
    assert grafted.n_taxa == 20
    assert set(grafted.ids) == set(ids)

    # Specifically test grafting multiple queries onto edge 0
    pl0 = Placements(
        backbone=bb,
        query_ids=("qA", "qB", "qC"),
        edges=np.array([0, 0, 0], dtype=np.intp),
        delta_L=np.array([0.1, 0.2, 0.3]),
        pendant=np.array([0.05, 0.06, 0.07]),
        distal=np.array([0.03, 0.01, 0.02]),
        d_low=np.zeros(3),
        d_up=np.zeros(3),
    )
    g0 = pl0.graft(neg_as_zero=True)
    _validate_flattened_tree(g0)
    assert g0.n_taxa == len(bb_ids) + 3


def test_place_lazy_msa_and_errors():
    rng = np.random.default_rng(19)
    bases = np.array(list("ACGT"))
    seqs = ["".join(bases[rng.integers(0, 4, size=100)]) for _ in range(14)]
    ids = tuple(f"s{i}" for i in range(14))
    ldm = LazyDistanceMatrix.from_msa(seqs, metric="k2p", max_dist=5.0, ids=ids)
    dense = ldm.to_dense()

    bb = bme((dense[:8, :8], ids[:8]))
    pl_lazy = place(bb, ldm, threads=2)
    pl_dense = place(bb, (dense, ids), threads=1)
    np.testing.assert_array_equal(pl_lazy.edges, pl_dense.edges)
    np.testing.assert_allclose(pl_lazy.delta_L, pl_dense.delta_L, rtol=1e-12)
    np.testing.assert_allclose(pl_lazy.pendant, pl_dense.pendant, rtol=1e-12)
    np.testing.assert_allclose(pl_lazy.distal, pl_dense.distal, rtol=1e-12)

    # NaN error check
    dm_nan = dense.copy()
    dm_nan[10, 2] = dm_nan[2, 10] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        place(bb, (dm_nan, ids))

    # Overlap error check
    with pytest.raises(ValueError, match="already present"):
        place(bb, (dense, ids), queries=[ids[0]])


# ---------------------------------------------------------------------------
# 3. Sequential Backbone Growth (`bme(..., backbone=...)`)
# ---------------------------------------------------------------------------


def test_bme_backbone_matches_from_scratch():
    dm, ids = _make_additive_tree_dm(25, seed=77, noise=0.09)
    t_full = bme((dm, ids), neg_as_zero=False)

    # Build backbone on first 10 taxa, then grow sequentially to 25 taxa
    bb = bme((dm[:10, :10], ids[:10]), neg_as_zero=False)
    t_grown = bme((dm, ids), backbone=bb, neg_as_zero=False, threads=2)
    _validate_flattened_tree(t_grown)
    np.testing.assert_array_equal(t_grown.topology, t_full.topology)
    np.testing.assert_allclose(t_grown.lengths, t_full.lengths, rtol=1e-12)

    # Also test lazy MSA with backbone in non-prefix order
    rng = np.random.default_rng(88)
    bases = np.array(list("ACGT"))
    seqs = ["".join(bases[rng.integers(0, 4, size=90)]) for _ in range(16)]
    m_ids = tuple(f"m{i}" for i in range(16))
    ldm = LazyDistanceMatrix.from_msa(seqs, metric="jc69", max_dist=5.0, ids=m_ids)
    bb_sub = bme(ldm.subset([10, 3, 14, 1, 7]))
    t_lazy = bme(ldm, backbone=bb_sub, threads=2)
    t_dense = bme((ldm.to_dense(), m_ids), backbone=bb_sub, threads=1)
    _validate_flattened_tree(t_lazy)
    np.testing.assert_allclose(t_lazy.total_length, t_dense.total_length, rtol=1e-12)


# ---------------------------------------------------------------------------
# 4. Exact BME Tree-Fusing (`fuse` & `bme(..., starts=k, fuse=True)`)
# ---------------------------------------------------------------------------


def test_l_int_telescoping_identity_exact():
    """Verify exact Pauplin L_int(A) for BOTH lower clades u^L and complement clades u^U."""
    dm, ids = _make_additive_tree_dm(16, seed=123, noise=0.15)
    tr = bme((dm, ids), neg_as_zero=False)
    ad2, lens, total_L, order, _, _ = _compute_tree_ad2(dm, tr.topology)
    rng = np.random.default_rng(1)
    h = rng.integers(0, 1 << 64, size=(16, 2), dtype=np.uint64)
    _, _, nl, L_int_low, L_int_up = _hash_and_score_clades(
        tr.topology, order, ad2, total_L, h[:, 0], h[:, 1]
    )

    # Build unrooted adjacency for path-length hops (including leaf 0 attached to node 0)
    n = tr.topology.shape[0]
    adj: dict[int, list[int]] = {u: [] for u in range(-1, n)}
    adj[-1].append(0)
    adj[0].append(-1)
    for u in range(1, n):
        p = int(tr.topology[u, 2])
        adj[u].append(p)
        adj[p].append(u)

    all_leaves = [(-1, 0)] + [
        (u, int(tr.topology[u, 1])) for u in range(1, n) if int(tr.topology[u, 0]) == 0
    ]

    def _bf_pauplin(leaf_list):
        bf = 0.0
        for idx_i in range(len(leaf_list)):
            wi, ti = leaf_list[idx_i]
            hop = {wi: 0}
            q = [wi]
            while q:
                x = q.pop()
                for y in adj[x]:
                    if y not in hop:
                        hop[y] = hop[x] + 1
                        q.append(y)
            for idx_j in range(idx_i + 1, len(leaf_list)):
                wj, tj = leaf_list[idx_j]
                bf += (2.0 ** (1 - hop[wj])) * float(dm[ti, tj])
        return bf

    for u in range(1, n):
        if int(tr.topology[u, 0]) == 0:
            continue
        leaves = []
        stk = [u]
        while stk:
            w = stk.pop()
            if int(tr.topology[w, 0]) == 0:
                leaves.append((w, int(tr.topology[w, 1])))
            else:
                stk.append(int(tr.topology[w, 0]))
                stk.append(int(tr.topology[w, 1]))
        assert len(leaves) == int(nl[u])
        np.testing.assert_allclose(L_int_low[u], _bf_pauplin(leaves), rtol=1e-12, atol=1e-13)
        leaf_set = {w for w, _ in leaves}
        comp_leaves = [(w, t) for w, t in all_leaves if w not in leaf_set]
        np.testing.assert_allclose(L_int_up[u], _bf_pauplin(comp_leaves), rtol=1e-12, atol=1e-13)


def test_fuse_recovers_strictly_better_composite_tree():
    """Tree 1 has optimal clade A + scrambled clade B; Tree 2 has scrambled A + optimal B."""
    # Exact additive tree with two clear 4-leaf clades A=(1,2,3,4) and B=(5,6,7,8) + root 0
    nwk_true = (
        "((((t1:0.1,t2:0.1):0.4,(t3:0.1,t4:0.1):0.4):0.5,"
        "((t5:0.1,t6:0.1):0.4,(t7:0.1,t8:0.1):0.4):0.5):0.3,t0:0.2);"
    )
    ids = tuple(f"t{i}" for i in range(9))
    tr_true = Tree.from_newick(nwk_true, ids=ids)
    dm = _patristic_dm(tr_true)

    # T1: clade A exact, clade B scrambled ((t5,t7),(t6,t8))
    t1 = Tree.from_newick(
        "((((t1:0.1,t2:0.1):0.4,(t3:0.1,t4:0.1):0.4):0.5,"
        "((t5:0.1,t7:0.1):0.4,(t6:0.1,t8:0.1):0.4):0.5):0.3,t0:0.2);",
        ids=ids,
    )
    # T2: clade A scrambled ((t1,t3),(t2,t4)), clade B exact
    t2 = Tree.from_newick(
        "((((t1:0.1,t3:0.1):0.4,(t2:0.1,t4:0.1):0.4):0.5,"
        "((t5:0.1,t6:0.1):0.4,(t7:0.1,t8:0.1):0.4):0.5):0.3,t0:0.2);",
        ids=ids,
    )

    t_fused, st = fuse([t1, t2], (dm, ids), return_stats=True, neg_as_zero=False)
    _validate_flattened_tree(t_fused)
    assert st["n_swaps"] >= 1
    assert st["final_L"] < st["init_best_L"] - 1e-6
    np.testing.assert_allclose(t_fused.total_length, tr_true.total_length, rtol=1e-11)
    np.testing.assert_allclose(_patristic_dm(t_fused), dm, rtol=1e-11)


def test_bme_multistart_and_fuse_guarantee():
    dm, ids = _make_additive_tree_dm(30, seed=404, noise=0.18)
    t_best, st_b = bme((dm, ids), starts=6, fuse=False, seed=42, return_stats=True, neg_as_zero=False)
    t_fused, _st_f = bme((dm, ids), starts=6, fuse=True, seed=42, return_stats=True, neg_as_zero=False)
    _validate_flattened_tree(t_best)
    _validate_flattened_tree(t_fused)
    assert len(st_b["start_lengths"]) == 6
    assert t_best.total_length == pytest.approx(min(st_b["start_lengths"]), rel=1e-12)
    assert t_fused.total_length <= t_best.total_length + 1e-10


# ---------------------------------------------------------------------------
# 5. Recursive Virtual-Anchor Divide-and-Conquer (`bmel.dnc`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m,max_size", [(24, 6), (45, 6), (60, 10)])
def test_dnc_exact_additive_recovery_multilevel(m: int, max_size: int):
    """Virtual-Anchor DnC must recover EXACT topology AND EXACT branch lengths on additive trees!"""
    dm, ids = _make_additive_tree_dm(m, seed=500 + m, noise=0.0)
    tr, st = dnc(
        (dm, ids),
        max_size=max_size,
        neg_as_zero=False,
        threads=2,
        return_stats=True,
    )
    _validate_flattened_tree(tr)
    assert st["max_depth"] >= 2
    pat = _patristic_dm(tr)
    np.testing.assert_allclose(pat, dm, rtol=1e-10, atol=1e-11)


def test_dnc_options_lazy_backbone_refine_starts():
    dm, ids = _make_additive_tree_dm(32, seed=612, noise=0.08)

    # 1) Dense with backbone + nni=True / spr=True
    bb = bme((dm[:7, :7], ids[:7]))
    t_nni, _st_n = dnc((dm, ids), max_size=10, backbone=bb, nni=True, return_stats=True, threads=2)
    t_spr, _st_s = dnc((dm, ids), max_size=10, backbone=bb, nni=True, spr=True, spr_radius=6, return_stats=True, threads=2)
    t_spr_only = dnc((dm, ids), max_size=10, backbone=bb, spr=True, spr_radius=6, threads=2)
    _validate_flattened_tree(t_nni)
    _validate_flattened_tree(t_spr)
    _validate_flattened_tree(t_spr_only)
    assert t_nni.n_taxa == 32 and t_spr.n_taxa == 32 and t_spr_only.n_taxa == 32

    # 2) Multi-start + fuse on DnC
    t_ms, st_ms = dnc((dm, ids), max_size=10, starts=3, fuse=True, seed=9, return_stats=True)
    _validate_flattened_tree(t_ms)
    assert st_ms["fused"] is True
    assert st_ms["fuse_stats"]["final_L"] <= st_ms["fuse_stats"]["init_best_L"] + 1e-10

    # 3) Matrix-free lazy DNA MSA input (incl. shuffled starts using zero-copy cross_block!)
    rng = np.random.default_rng(707)
    bases = np.array(list("ACGT"))
    seqs = ["".join(bases[rng.integers(0, 4, size=100)]) for _ in range(28)]
    s_ids = tuple(f"seq{i}" for i in range(28))
    ldm = LazyDistanceMatrix.from_msa(seqs, metric="k2p", max_dist=5.0, ids=s_ids)
    t_lazy = dnc(ldm, max_size=8, nni=True, threads=2)
    t_dense = dnc((ldm.to_dense(), s_ids), max_size=8, nni=True, threads=1)
    _validate_flattened_tree(t_lazy)
    np.testing.assert_allclose(t_lazy.total_length, t_dense.total_length, rtol=1e-11)

    t_lazy_ms = dnc(ldm, max_size=8, nni=True, starts=2, seed=17, threads=2)
    t_dense_ms = dnc((ldm.to_dense(), s_ids), max_size=8, nni=True, starts=2, seed=17, threads=1)
    np.testing.assert_allclose(t_lazy_ms.total_length, t_dense_ms.total_length, rtol=1e-11)


def test_dnc_terminates_on_adversarial_caterpillar():
    """Adversarial caterpillar where many queries pile onto a single edge must still terminate."""
    m = 20
    dm = np.zeros((m, m), dtype=np.float64)
    # Caterpillar along path 0-1-2-...-(m-1) with short pendant lengths
    for i in range(m):
        for j in range(i + 1, m):
            dm[i, j] = dm[j, i] = abs(j - i) * 0.2 + 0.1
    ids = tuple(f"c{i}" for i in range(m))
    tr = dnc((dm, ids), max_size=4, neg_as_zero=False)
    _validate_flattened_tree(tr)
    np.testing.assert_allclose(_patristic_dm(tr), dm, rtol=1e-10, atol=1e-11)


# ---------------------------------------------------------------------------
# 6. CLI end-to-end tests for all new v0.4.0 flags
# ---------------------------------------------------------------------------


def test_cli_v04_workflows(tmp_path: Path):
    dm, ids = _make_additive_tree_dm(20, seed=909, noise=0.10)
    phy = tmp_path / "dm.phy"
    write_phylip_dm(dm, ids, path=phy, layout="lower")

    # Backbone on first 8 taxa
    bb_path = tmp_path / "bb.nwk"
    bme((dm[:8, :8], ids[:8])).write(bb_path)

    # 1) --backbone + --place -> .jplace
    jp_out = tmp_path / "out.jplace"
    rc = cli_main(["-i", str(phy), "-b", str(bb_path), "--place", "-o", str(jp_out), "-v"])
    assert rc == 0
    jp_data = json.loads(jp_out.read_text(encoding="utf-8"))
    assert jp_data["version"] == 3 and len(jp_data["placements"]) == 12

    # 2) --backbone + --place --graft -> Newick
    gr_out = tmp_path / "grafted.nwk"
    rc = cli_main(["-i", str(phy), "-b", str(bb_path), "--place", "--graft", "-o", str(gr_out)])
    assert rc == 0
    assert Tree.from_newick(gr_out, ids=ids).n_taxa == 20

    # 3) --backbone alone -> sequential exact BME growth
    seq_out = tmp_path / "grown.nwk"
    rc = cli_main(["-i", str(phy), "-b", str(bb_path), "-o", str(seq_out)])
    assert rc == 0
    assert Tree.from_newick(seq_out, ids=ids).n_taxa == 20

    # 4) --divide + --nni + --starts + --fuse
    dnc_out = tmp_path / "dnc.nwk"
    rc = cli_main([
        "-i", str(phy), "--divide", "8", "--nni", "--batch",
        "--starts", "2", "--fuse", "--seed", "5", "-o", str(dnc_out), "-v",
    ])
    assert rc == 0
    assert Tree.from_newick(dnc_out, ids=ids).n_taxa == 20

    # 5) --starts + --fuse on bme + standalone --fuse-trees
    t1_out = tmp_path / "t1.nwk"
    t2_out = tmp_path / "t2.nwk"
    assert cli_main(["-i", str(phy), "--starts", "1", "--seed", "1", "-o", str(t1_out)]) == 0
    assert cli_main(["-i", str(phy), "--starts", "1", "--seed", "2", "-o", str(t2_out)]) == 0
    fused_out = tmp_path / "fused.nwk"
    rc = cli_main(["-i", str(phy), "--fuse-trees", str(t1_out), str(t2_out), "-o", str(fused_out)])
    assert rc == 0
    assert Tree.from_newick(fused_out, ids=ids).n_taxa == 20

    # 6) Helpful CLI error checks for invalid flag combinations
    with pytest.raises(SystemExit):
        cli_main(["-i", str(phy), "--fuse", "-o", str(fused_out)])
    with pytest.raises(SystemExit):
        cli_main(["-i", str(phy), "--divide", "2", "-o", str(fused_out)])


def test_review_regressions_outgroup_newick_reroot_and_empty_place():
    # 1) Outgroup-rooted binary Newick preserves merged root branch length
    outgroup_nwk = "(out:0.2,(a:0.1,(b:0.3,c:0.4):0.5):0.6);"
    tr = Tree.from_newick(outgroup_nwk)
    assert tr.ids[0] == "out"
    np.testing.assert_allclose(tr.lengths[0], 0.8, rtol=1e-14)
    np.testing.assert_allclose(tr.total_length, 2.1, rtol=1e-14)

    # 2) Direct O(depth) flattened re-rooting matches patristic DM bit-for-bit across all depths
    dm, ids = _make_additive_tree_dm(25, seed=818, noise=0.0)
    rng = np.random.default_rng(818)
    for _ in range(8):
        perm = rng.permutation(25).astype(np.intp)
        sub_dm = dm[np.ix_(perm, perm)]
        tr_p = bme((sub_dm, tuple(ids[i] for i in perm)), neg_as_zero=False)
        remapped_topo, remapped_lens = _remap_topology_taxa(
            tr_p.topology, tr_p.lengths, perm, ids
        )
        tr_back = Tree(remapped_topo, ids, remapped_lens)
        _validate_flattened_tree(tr_back)
        np.testing.assert_allclose(_patristic_dm(tr_back), dm, rtol=1e-13, atol=1e-14)

    # 3) Empty query placement (queries=[] and B == m)
    tr_full = bme((dm[:6, :6], ids[:6]))
    pl_empty = place(tr_full, (dm[:6, :6], ids[:6]))
    assert len(pl_empty) == 0
    assert pl_empty.to_jplace()["placements"] == []
    assert pl_empty.graft().n_taxa == 6

    # 4) Hybrid parallel ThreadPoolExecutor in dnc: threads=1 == threads=4 bit-for-bit
    dm_big, ids_big = _make_additive_tree_dm(120, seed=999, noise=0.08)
    t_ser = dnc((dm_big, ids_big), max_size=12, nni=True, threads=1, neg_as_zero=False)
    t_par = dnc((dm_big, ids_big), max_size=12, nni=True, threads=4, neg_as_zero=False)
    _validate_flattened_tree(t_par)
    np.testing.assert_array_equal(t_par.topology, t_ser.topology)
    np.testing.assert_allclose(t_par.lengths, t_ser.lengths, rtol=1e-13, atol=1e-14)

    # Also verify lazy MSA parallel clusters match serial
    rng_m = np.random.default_rng(1001)
    bases = np.array(list("ACGT"))
    seqs = ["".join(bases[rng_m.integers(0, 4, size=80)]) for _ in range(100)]
    s_ids = tuple(f"s{i:03d}" for i in range(100))
    ldm_m = LazyDistanceMatrix.from_msa(seqs, metric="k2p", max_dist=5.0, ids=s_ids)
    t_l1 = dnc(ldm_m, max_size=12, nni=True, threads=1, neg_as_zero=False)
    t_l4 = dnc(ldm_m, max_size=12, nni=True, threads=4, neg_as_zero=False)
    np.testing.assert_array_equal(t_l4.topology, t_l1.topology)
    np.testing.assert_allclose(t_l4.lengths, t_l1.lengths, rtol=1e-13, atol=1e-14)


def test_dedup_exactness_edge_cases_and_cli(tmp_path: Path):
    # 1) DNA alignment with duplicates (incl. root taxon 0 duplicates + 6-copy group + F81)
    rng = np.random.default_rng(2026)
    bases = np.array(list("ACGT"))
    uniq_seqs = ["".join(bases[rng.integers(0, 4, size=100)]) for _ in range(10)]
    # Construct 22 sequences: 3 copies of seq 0 (root!), 6 copies of seq 3, 2 copies of seq 7, etc.
    dup_map = [0, 1, 0, 2, 3, 3, 4, 3, 5, 3, 6, 7, 3, 8, 9, 0, 3, 7, 2, 1, 5, 9]
    seqs = [uniq_seqs[i] for i in dup_map]
    ids = tuple(f"s{i:02d}" for i in range(len(seqs)))

    for metric in ("pdist", "f81"):
        ldm = LazyDistanceMatrix.from_msa(seqs, metric=metric, max_dist=5.0, ids=ids)
        u_dm, groups = ldm.deduplicate(threads=2)
        assert len(u_dm) == 10
        assert sum(len(g) for g in groups) == 22

        tr_u = bme(u_dm, neg_as_zero=False)
        tr_dedup, st = bme(ldm, dedup=True, neg_as_zero=False, return_stats=True, threads=2)
        _validate_flattened_tree(tr_dedup)
        assert st["n_unique"] == 10 and st["n_duplicates"] == 12
        # Exact BME monophyletic-duplicate invariance theorem: L(T_full) == L(T_unique)!
        np.testing.assert_allclose(tr_dedup.total_length, tr_u.total_length, rtol=1e-12)
        full_dm = ldm.to_dense()
        np.testing.assert_allclose(
            _brute_force_pauplin(tr_dedup.topology, full_dm), tr_u.total_length, rtol=1e-11
        )
        # All pairs inside every duplicate group have patristic distance 0.0
        pat = _patristic_dm(tr_dedup)
        for g in groups:
            for a in g:
                for b in g:
                    assert pat[a, b] == pytest.approx(0.0, abs=1e-14)

    # 2) dnc with dedup=True + protein + features (-0.0 vs +0.0 normalization)
    ldm_dna = LazyDistanceMatrix.from_msa(seqs, metric="k2p", max_dist=5.0, ids=ids)
    tr_dnc, st_d = dnc(ldm_dna, max_size=6, nni=True, dedup=True, return_stats=True, threads=2)
    _validate_flattened_tree(tr_dnc)
    assert tr_dnc.n_taxa == 22 and st_d["n_unique"] == 10

    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    p_uniq = ["".join(aa[rng.integers(0, 20, size=50)]) for _ in range(5)]
    p_seqs = [p_uniq[i] for i in [0, 1, 2, 0, 3, 4, 2, 2]]
    ldm_prot = LazyDistanceMatrix.from_msa(p_seqs, metric="jc20", seqtype="protein", max_dist=20.0)
    tr_prot = bme(ldm_prot, dedup=True)
    _validate_flattened_tree(tr_prot)
    assert tr_prot.n_taxa == 8

    X = np.array([[0.0, 1.0], [-0.0, 1.0], [1.0, 0.0], [0.0, 2.0], [1.0, 0.0]], dtype=np.float64)
    ldm_feat = LazyDistanceMatrix.from_features(X, metric="euclidean")
    u_feat, f_groups = ldm_feat.deduplicate()
    assert len(u_feat) == 3 and f_groups[0] == [0, 1] and f_groups[1] == [2, 4]
    tr_feat = bme(ldm_feat, dedup=True)
    _validate_flattened_tree(tr_feat)

    # 3) Degenerate edge cases: U == 1 (all identical) and U == 2 (with & without root dups)
    ldm_u1 = LazyDistanceMatrix.from_msa([uniq_seqs[0]] * 7, metric="pdist")
    tr_u1 = bme(ldm_u1, dedup=True)
    _validate_flattened_tree(tr_u1)
    assert tr_u1.n_taxa == 7 and tr_u1.total_length == pytest.approx(0.0, abs=1e-14)

    for pattern in ([0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 1]):
        s_u2 = [uniq_seqs[i] for i in pattern]
        ldm_u2 = LazyDistanceMatrix.from_msa(s_u2, metric="pdist")
        d01 = ldm_u2[0, pattern.index(1)]
        tr_u2 = bme(ldm_u2, dedup=True)
        _validate_flattened_tree(tr_u2)
        assert tr_u2.n_taxa == len(pattern)
        np.testing.assert_allclose(tr_u2.total_length, d01, rtol=1e-13)
        pat_u2 = _patristic_dm(tr_u2)
        for i, gi in enumerate(pattern):
            for j, gj in enumerate(pattern):
                exp = 0.0 if gi == gj else d01
                np.testing.assert_allclose(pat_u2[i, j], exp, rtol=1e-13, atol=1e-14)

    # 4) Reject dedup=True on distance matrices
    dm_dense, d_ids = _make_additive_tree_dm(8, seed=11)
    with pytest.raises(ValueError, match="raw-data"):
        bme((dm_dense, d_ids), dedup=True)
    with pytest.raises(ValueError, match="raw-data"):
        LazyDistanceMatrix.from_dense(dm_dense, ids=d_ids).deduplicate()

    # 5) CLI --dedup on FASTA (standard + --nni --spr, --divide, and rejection on PHYLIP DM)
    fa = tmp_path / "dups.fa"
    fa.write_text("".join(f">{tid}\n{s}\n" for tid, s in zip(ids, seqs)), encoding="ascii")
    out1 = tmp_path / "dedup_nni.nwk"
    assert cli_main(["-i", str(fa), "--metric", "pdist", "--dedup", "--nni", "--spr", "--batch", "-o", str(out1), "-v"]) == 0
    assert Tree.from_newick(out1, ids=ids).n_taxa == 22

    out2 = tmp_path / "dedup_dnc.nwk"
    assert cli_main(["-i", str(fa), "--metric", "pdist", "--dedup", "--divide", "6", "--nni", "-o", str(out2)]) == 0
    assert Tree.from_newick(out2, ids=ids).n_taxa == 22

    phy = tmp_path / "mat.phy"
    write_phylip_dm(dm_dense, d_ids, path=phy)
    with pytest.raises(SystemExit):
        cli_main(["-i", str(phy), "--dedup", "-o", str(out1)])


# =============================================================================
# 8. Audit Regression Tests (v0.4.1): rooting-invariant fuse, DnC stack safety,
#    jplace v3 strict compliance, Inf/NaN guards, Tree.from_skbio, CLI flags
# =============================================================================


def test_fuse_rooting_invariance_complement_clade():
    """fuse() must recover the optimal composite tree even when ids[0] sits inside the scrambled clade."""
    nwk_true = (
        "((((t0:0.1,t1:0.1):0.4,(t2:0.1,t3:0.1):0.4):0.5,"
        "((t4:0.1,t5:0.1):0.4,(t6:0.1,t7:0.1):0.4):0.5):0.3,t8:0.2);"
    )
    ids = tuple(f"t{i}" for i in range(9))
    tr_true = Tree.from_newick(nwk_true, ids=ids)
    dm = _patristic_dm(tr_true)

    # T1: scrambled clade containing t0 (ids[0]), optimal complement (t4..t7)
    t1 = Tree.from_newick(
        "((((t0:0.1,t2:0.1):0.4,(t1:0.1,t3:0.1):0.4):0.5,"
        "((t4:0.1,t5:0.1):0.4,(t6:0.1,t7:0.1):0.4):0.5):0.3,t8:0.2);",
        ids=ids,
    )
    # T2: optimal clade containing t0, heavily scrambled complement (higher total L than T1)
    t2 = Tree.from_newick(
        "((((t0:0.1,t1:0.1):0.4,(t2:0.1,t3:0.1):0.4):0.5,"
        "((t4:0.1,t6:0.1):0.4,(t5:0.1,t7:0.1):0.4):0.5):0.3,t8:0.2);",
        ids=ids,
    )
    # Make T2 strictly longer than T1 by breaking another split inside t4..t7
    t2_worse = Tree.from_newick(
        "((((t0:0.1,t1:0.1):0.4,(t2:0.1,t3:0.1):0.4):0.5,"
        "(((t4:0.1,t6:0.1):0.4,t7:0.1):0.4,t5:0.1):0.5):0.3,t8:0.2);",
        ids=ids,
    )

    fused, st = fuse([t1, t2_worse], (dm, ids), neg_as_zero=False, return_stats=True)
    np.testing.assert_allclose(fused.total_length, tr_true.total_length, rtol=1e-12, atol=1e-12)
    assert st["n_swaps"] >= 1

    # Also verify exact invariance across float32 and negative tol rejection
    fused32 = fuse([t1, t2], (dm.astype(np.float32), ids), neg_as_zero=False)
    np.testing.assert_allclose(fused32.total_length, tr_true.total_length, rtol=1e-5, atol=1e-5)

    with pytest.raises(ValueError, match="tol"):
        fuse([t1, t2], (dm, ids), tol=-1e-3)


def test_dnc_no_recursion_error_on_zero_star_and_deep_comb():
    """dnc() handles 2,200 identical/zero-distance taxa with max_size=4 without RecursionError."""
    X_zero = np.zeros((2200, 1), dtype=np.float64)
    ldm_zero = LazyDistanceMatrix.from_features(X_zero, metric="euclidean")
    tr, st = dnc(ldm_zero, max_size=4, return_stats=True)
    _validate_flattened_tree(tr)
    assert tr.n_taxa == 2200
    assert st["max_depth"] < 20  # Star tie distribution collapses depth to O(log N)

    # Also test a genuine non-zero deeply unbalanced comb where queries pile onto one edge
    # (verifies explicit work stack + zero-copy views never hit RecursionError, and
    # deterministic strided backbone keeps depth O(log N) on sorted comb inputs!)
    n_comb = 120
    dm_comb = np.zeros((n_comb, n_comb), dtype=np.float64)
    for i in range(n_comb):
        for j in range(i + 1, n_comb):
            dm_comb[i, j] = dm_comb[j, i] = float(j - i) + 0.1
    tr_c, st_c = dnc(LazyDistanceMatrix.from_dense(dm_comb), max_size=4, return_stats=True)
    _validate_flattened_tree(tr_c)
    assert tr_c.n_taxa == n_comb
    # With evenly-spaced striding (D-005), a sorted 120-taxon comb spans the full range
    # at every level and finishes in O(log N) depth (instead of 58 levels!)
    assert st_c["max_depth"] <= 10
    # Verify exact additive patristic recovery on multi-depth strided DnC!
    dm_add, ids_add = _make_additive_tree_dm(60, seed=314, noise=0.0)
    tr_add, st_add = dnc(
        LazyDistanceMatrix.from_dense(dm_add, ids=ids_add),
        max_size=6,
        neg_as_zero=False,
        return_stats=True,
    )
    _validate_flattened_tree(tr_add)
    assert st_add["max_depth"] >= 2
    np.testing.assert_allclose(_patristic_dm(tr_add), dm_add, rtol=1e-11, atol=1e-12)


def test_dnc_nested_virtual_anchor_callable_and_full_backbone():
    """dnc() keeps nested virtual_anchor(callable) single-threaded and honors fixed B==m backbone."""
    dm, ids = _make_additive_tree_dm(18, seed=91, noise=0.05)

    def _metric(rows, cols):
        return dm[np.ix_(rows, cols)]

    ldm_cb = LazyDistanceMatrix(list(range(18)), _metric, ids=ids)
    tr_cb = dnc(ldm_cb, max_size=6, nni=True, threads=2)
    _validate_flattened_tree(tr_cb)
    assert tr_cb.n_taxa == 18

    # Fixed backbone with B == m must NOT be silently mutated by nni=True / spr=True
    dm_sub, ids_sub = _make_additive_tree_dm(8, seed=92, noise=0.2)
    # Deliberately suboptimal backbone topology
    rng = np.random.default_rng(7)
    dm_rand = rng.uniform(0.1, 1.0, (8, 8))
    dm_rand = 0.5 * (dm_rand + dm_rand.T)
    np.fill_diagonal(dm_rand, 0.0)
    bb = bme((dm_rand, ids_sub))
    tr_fixed = dnc((dm_sub, ids_sub), max_size=6, backbone=bb, nni=True, spr=True)
    np.testing.assert_array_equal(tr_fixed.topology, bb.topology)


def test_place_inf_guard_jplace_v3_and_neg_as_zero_consistency(tmp_path: Path):
    """place() rejects Inf, emits root {2B-3} tag, clamps distal to formatted len, and clamps consistently."""
    dm, ids = _make_additive_tree_dm(10, seed=55, noise=0.0)
    bb = bme((dm[:5, :5], ids[:5]))

    dm_inf = dm.copy()
    dm_inf[0, 6] = dm_inf[6, 0] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        place(bb, (dm_inf, ids))

    pl = place(bb, (dm, ids), neg_as_zero=True)
    assert np.all(pl.pendant >= 0.0)
    assert np.all(pl.distal >= 0.0)
    jp = pl.to_jplace(neg_as_zero=True, precision=4)
    # Strict jplace v3 root edge tag {2*B - 3}
    assert jp["tree"].endswith(f"){{{2 * 5 - 3}}};")
    # Distal must not exceed formatted branch length
    for entry in jp["placements"]:
        e, _, _, dist, pend = entry["p"][0]
        elen_fmt = float(f"{max(0.0, float(pl.backbone.lengths[e])):.4g}")
        assert dist <= elen_fmt
        assert pend >= 0.0

    # write_jplace must reject NaN/Inf via allow_nan=False
    bad_pl = Placements(
        backbone=bb,
        query_ids=("q0",),
        edges=np.array([0]),
        delta_L=np.array([np.nan]),
        pendant=np.array([0.1]),
        distal=np.array([0.05]),
        d_low=np.array([0.1]),
        d_up=np.array([0.1]),
    )
    with pytest.raises(ValueError):
        bad_pl.write_jplace(tmp_path / "bad.jplace")


def test_newick_malformed_and_cli_flags(tmp_path: Path):
    """Reject unclosed parens/quotes in Newick and check CLI --fuse-trees / --divide --spr."""
    with pytest.raises(ValueError, match="Unclosed"):
        Tree.from_newick("(a,(b,c);")
    with pytest.raises(ValueError, match="Unterminated"):
        Tree.from_newick("('unterminated,b,c);")

    dm, ids = _make_additive_tree_dm(8, seed=44)
    phy = tmp_path / "m.phy"
    write_phylip_dm(dm, ids, path=phy)
    t1 = tmp_path / "t1.nwk"
    t2 = tmp_path / "t2.nwk"
    bme((dm, ids)).write(t1)
    bme((dm, ids)).write(t2)
    out = tmp_path / "out.nwk"

    # --fuse-trees mutually exclusive with --divide
    with pytest.raises(SystemExit):
        cli_main(["-i", str(phy), "--fuse-trees", str(t1), str(t2), "--divide", "5", "-o", str(out)])

    # --divide --spr without --spr-radius runs cleanly (unbounded exact SPR)
    assert cli_main(["-i", str(phy), "--divide", "5", "--spr", "-o", str(out)]) == 0
    assert Tree.from_newick(out, ids=ids).n_taxa == 8


def test_tree_from_skbio_preserves_lengths_with_special_names():
    """Tree.from_skbio preserves exact float64 branch lengths directly without Newick loss."""
    skbio_tree = pytest.importorskip("skbio.tree")
    tn = skbio_tree.TreeNode.read(["((('taxon a':0.123456789,'taxon b':0.234567891):0.345678912,'taxon c':0.456789123):0.567891234,'taxon d':0.678912345);"])
    tr = Tree.from_skbio(tn)
    np.testing.assert_allclose(
        tr.total_length,
        0.123456789 + 0.234567891 + 0.345678912 + 0.456789123 + 0.567891234 + 0.678912345,
        rtol=1e-13,
    )
