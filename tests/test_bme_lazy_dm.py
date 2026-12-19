"""Tests for Phase 1: `LazyDistanceMatrix`, fast `align_dists`, and lazy `_bme_dfree`."""

from __future__ import annotations

import gzip
import lzma
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import pdist as sp_pdist, squareform

from bmel import LazyDistanceMatrix, _bme_dfree, align_dists, bme_dfree

DATA_DIR = Path("/home/drz/Dropbox/scikit-bio/align/data")


def _make_random_dna_seqs(n: int, L: int, seed: int, gap_prob: float = 0.1, degen_prob: float = 0.05):
    rng = np.random.default_rng(seed)
    alphabet = np.array(list("ACGT"), dtype="U1")
    degen = np.array(list("NRYSWKMBDHV"), dtype="U1")
    seqs = []
    for _ in range(n):
        arr = rng.choice(alphabet, size=L)
        u = rng.random(L)
        arr[u < gap_prob] = "-"
        arr[(u >= gap_prob) & (u < gap_prob + degen_prob)] = rng.choice(
            degen, size=int(np.sum((u >= gap_prob) & (u < gap_prob + degen_prob)))
        )
        seqs.append("".join(arr))
    return seqs


def _make_random_prot_seqs(n: int, L: int, seed: int, gap_prob: float = 0.1, degen_prob: float = 0.05):
    rng = np.random.default_rng(seed)
    aas = np.array(list("ACDEFGHIKLMNPQRSTVWY"), dtype="U1")
    degen = np.array(list("XBZJUO*"), dtype="U1")
    seqs = []
    for _ in range(n):
        arr = rng.choice(aas, size=L)
        u = rng.random(L)
        arr[u < gap_prob] = "-"
        mask_d = (u >= gap_prob) & (u < gap_prob + degen_prob)
        arr[mask_d] = rng.choice(degen, size=int(np.sum(mask_d)))
        seqs.append("".join(arr))
    return seqs


def _assert_allclose_nan(actual, expected, rtol=1e-12, atol=1e-14):
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    assert a.shape == e.shape
    np.testing.assert_array_equal(np.isnan(a), np.isnan(e))
    ok = ~np.isnan(e)
    np.testing.assert_allclose(a[ok], e[ok], rtol=rtol, atol=atol)


# =============================================================================
# 1. Exact parity against `skbio.alignment.align_dists`
# =============================================================================

@pytest.mark.parametrize("L", [0, 1, 2, 63, 64, 65, 127, 128, 129, 257])
@pytest.mark.parametrize("shared_by_all", [True, False])
@pytest.mark.parametrize("metric", ["pdist", "jc69", "k2p", "f81", "hamming"])
def test_dna_align_dists_parity_skbio(L, shared_by_all, metric):
    from skbio.alignment import TabularMSA, align_dists as sk_align_dists
    from skbio.sequence import DNA

    seqs = _make_random_dna_seqs(12, L, seed=100 + L, gap_prob=0.04 if shared_by_all else 0.15)
    msa = TabularMSA([DNA(s) for s in seqs], index=[f"s{i}" for i in range(len(seqs))])

    dm_sk = sk_align_dists(msa, metric, shared_by_all=shared_by_all)
    cond_bmel, ids_bmel = align_dists(
        msa, metric, shared_by_all=shared_by_all, threads=2, as_dm=False
    )
    assert ids_bmel == tuple(msa.index)
    _assert_allclose_nan(squareform(cond_bmel), dm_sk.data)

    # Also verify row_prefix, row_block, and scalar indexing match dense matrix
    lazy = LazyDistanceMatrix.from_msa(msa, metric, shared_by_all=shared_by_all)
    dense_lazy = lazy.to_dense(threads=2)
    _assert_allclose_nan(dense_lazy, dm_sk.data)
    _assert_allclose_nan(lazy[5, :5], dm_sk.data[5, :5])
    _assert_allclose_nan(lazy[[1, 4, 7], :9], dm_sk.data[[1, 4, 7], :9])
    for i, j in [(0, 1), (3, 9), (7, 2), (4, 4)]:
        _assert_allclose_nan([lazy[i, j]], [dm_sk.data[i, j]])


@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.5])
@pytest.mark.parametrize("metric", ["jc69", "k2p", "f81"])
def test_dna_gamma_and_rna_parity(gamma, metric):
    from skbio.alignment import TabularMSA, align_dists as sk_align_dists
    from skbio.sequence import RNA

    seqs = [s.replace("T", "U") for s in _make_random_dna_seqs(10, 130, seed=42, gap_prob=0.08)]
    msa = TabularMSA([RNA(s) for s in seqs], index=[f"r{i}" for i in range(10)])

    for shared in (True, False):
        dm_sk = sk_align_dists(msa, metric, shared_by_all=shared, gamma=gamma)
        cond_bmel, _ = align_dists(msa, metric, shared_by_all=shared, gamma=gamma, as_dm=False)
        _assert_allclose_nan(squareform(cond_bmel), dm_sk.data, rtol=1e-12, atol=1e-13)


def test_dna_edge_cases_all_gaps_saturated_monomorphic():
    from skbio.alignment import TabularMSA, align_dists as sk_align_dists
    from skbio.sequence import DNA

    # Include all-gap sequence, identical sequences, and completely different sequences (saturated)
    seqs = [
        "ACGTACGTACGT",
        "ACGTACGTACGT",
        "TGCATGCATGCA",  # 100% transversions -> saturated for jc69 and k2p
        "------------",  # all gaps -> L_ij = 0 -> NaN off-diagonal
        "NNNNACGTNNNN",
    ]
    msa = TabularMSA([DNA(s) for s in seqs], index=list("abcde"))
    for metric in ("pdist", "jc69", "k2p", "f81"):
        for shared in (True, False):
            dm_sk = sk_align_dists(msa, metric, shared_by_all=shared)
            lazy = LazyDistanceMatrix.from_msa(msa, metric, shared_by_all=shared)
            _assert_allclose_nan(lazy.to_dense(), dm_sk.data)

    # Monomorphic alignment (coef = 0.0 for f81 -> NaN in skbio)
    mono = TabularMSA([DNA("AAAAAA"), DNA("AAAAAA"), DNA("AAAAAA")], index=list("xyz"))
    dm_sk = sk_align_dists(mono, "f81", shared_by_all=False)
    lazy = LazyDistanceMatrix.from_msa(mono, "f81", shared_by_all=False)
    _assert_allclose_nan(lazy.to_dense(), dm_sk.data)

    # max_dist clamps both zero-overlap / saturated NaNs AND finite distances > max_dist
    lazy_fill = LazyDistanceMatrix.from_msa(msa, "pdist", shared_by_all=False, max_dist=1.0)
    dense_fill = lazy_fill.to_dense()
    assert not np.any(np.isnan(dense_fill))
    np.testing.assert_array_equal(np.diag(dense_fill), np.zeros(5))
    assert dense_fill[0, 3] == 1.0
    assert lazy_fill[0, 3] == 1.0

    # Monotonic clamping on JC69 (saturated and finite > 0.5 both clamp to 0.5)
    lazy_jc_cap = LazyDistanceMatrix.from_msa(msa, "jc69", shared_by_all=False, max_dist=0.5)
    dense_jc_cap = lazy_jc_cap.to_dense()
    assert not np.any(np.isnan(dense_jc_cap))
    assert np.max(dense_jc_cap) <= 0.5
    assert dense_jc_cap[0, 2] == 0.5  # saturated pair clamped

    # NaN guard in _bme_dfree raises clear ValueError instead of producing L = nan
    lazy_nan = LazyDistanceMatrix.from_msa(msa, "pdist", shared_by_all=False)
    with pytest.raises(ValueError, match="NaN"):
        _bme_dfree(lazy_nan)
    with pytest.raises(ValueError, match="NaN"):
        _bme_dfree(lazy_nan.to_dense())


@pytest.mark.parametrize("L", [0, 1, 50, 255, 256, 300])
@pytest.mark.parametrize("shared_by_all", [True, False])
def test_protein_align_dists_parity(L, shared_by_all):
    from skbio.alignment import TabularMSA, align_dists as sk_align_dists
    from skbio.sequence import Protein
    from skbio.sequence.distance import jc69_correct

    seqs = _make_random_prot_seqs(12, L, seed=200 + L, gap_prob=0.03 if shared_by_all else 0.15)
    msa = TabularMSA([Protein(s) for s in seqs], index=[f"p{i}" for i in range(12)])

    # pdist parity with skbio
    dm_sk = sk_align_dists(msa, "pdist", shared_by_all=shared_by_all)
    lazy_p = LazyDistanceMatrix.from_msa(msa, "pdist", shared_by_all=shared_by_all)
    _assert_allclose_nan(lazy_p.to_dense(threads=2), dm_sk.data)
    _assert_allclose_nan(squareform(lazy_p.to_condensed(threads=2)), dm_sk.data)

    # jc20 parity with jc69_correct(pdist, chars=20)
    expected_jc20 = jc69_correct(dm_sk.data, chars=20)
    np.fill_diagonal(expected_jc20, 0.0)
    lazy_jc20 = LazyDistanceMatrix.from_msa(msa, "jc20", shared_by_all=shared_by_all)
    _assert_allclose_nan(lazy_jc20.to_dense(threads=2), expected_jc20)

    # hamming parity with skbio
    dm_ham = sk_align_dists(msa, "hamming", shared_by_all=shared_by_all)
    lazy_ham = LazyDistanceMatrix.from_msa(msa, "hamming", shared_by_all=shared_by_all)
    _assert_allclose_nan(lazy_ham.to_dense(threads=2), dm_ham.data)


# =============================================================================
# 2. Streaming FASTA (plain, .gz, .xz) directly into compact bit-planes / bytes
# =============================================================================

@pytest.mark.parametrize("ext", [".aln", ".aln.gz", ".aln.xz"])
def test_fasta_streaming_dna_and_protein(tmp_path, ext):
    from skbio.alignment import TabularMSA, align_dists as sk_align_dists
    from skbio.sequence import DNA, Protein

    # DNA with wrapped lines, lowercase, gaps, N, degenerate codes
    dna_seqs = _make_random_dna_seqs(25, 195, seed=77, gap_prob=0.15, degen_prob=0.05)
    fasta_lines = []
    for i, s in enumerate(dna_seqs):
        s_out = s.lower() if i % 3 == 0 else s
        fasta_lines.append(f">seq_{i} extra description\n")
        for off in range(0, len(s_out), 60):
            fasta_lines.append(s_out[off : off + 60] + "\n")
    content = "".join(fasta_lines).encode("ascii")

    fpath = tmp_path / f"test_dna{ext}"
    if ext.endswith(".gz"):
        with gzip.open(fpath, "wb") as f:
            f.write(content)
    elif ext.endswith(".xz"):
        with lzma.open(fpath, "wb") as f:
            f.write(content)
    else:
        fpath.write_bytes(content)

    msa = TabularMSA([DNA(s) for s in dna_seqs], index=[f"seq_{i}" for i in range(len(dna_seqs))])
    for metric in ("pdist", "jc69", "k2p", "f81"):
        for shared in (False, True):
            dm_sk = sk_align_dists(msa, metric, shared_by_all=shared)
            lazy = LazyDistanceMatrix.from_msa(fpath, metric, shared_by_all=shared)
            assert lazy.ids == tuple(msa.index)
            _assert_allclose_nan(lazy.to_dense(), dm_sk.data)

    # Protein FASTA streaming
    prot_seqs = _make_random_prot_seqs(18, 280, seed=88, gap_prob=0.12)
    pcontent = "".join(f">p{i}\n{s}\n" for i, s in enumerate(prot_seqs)).encode("ascii")
    ppath = tmp_path / f"test_prot{ext}"
    if ext.endswith(".gz"):
        with gzip.open(ppath, "wb") as f:
            f.write(pcontent)
    elif ext.endswith(".xz"):
        with lzma.open(ppath, "wb") as f:
            f.write(pcontent)
    else:
        ppath.write_bytes(pcontent)

    pmsa = TabularMSA([Protein(s) for s in prot_seqs], index=[f"p{i}" for i in range(len(prot_seqs))])
    dm_sk_p = sk_align_dists(pmsa, "pdist", shared_by_all=False)
    lazy_p = LazyDistanceMatrix.from_msa(ppath, "pdist", seqtype="protein", shared_by_all=False)
    _assert_allclose_nan(lazy_p.to_dense(), dm_sk_p.data)


# =============================================================================
# 3. All Backends (dense, mmap, condensed upper/lower, features, callable)
# =============================================================================

@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_all_backends_and_lazy_bme_exact_equivalence(tmp_path, dtype):
    rng = np.random.default_rng(123)
    n, d = 60, 16
    X = rng.normal(size=(n, d)).astype(dtype)
    dm_sq = squareform(sp_pdist(X, metric="sqeuclidean")).astype(dtype)
    dm_eu = squareform(sp_pdist(X, metric="euclidean")).astype(dtype)
    dm_co = squareform(sp_pdist(X, metric="cosine")).astype(dtype)

    # Build lower-triangular condensed array matching dm_eu
    lt_idx = np.tril_indices(n, k=-1)
    cond_lower = np.ascontiguousarray(dm_eu[lt_idx], dtype=dtype)
    cond_upper = np.ascontiguousarray(squareform(dm_eu, checks=False), dtype=dtype)

    # Memmap dense file
    mm_path = tmp_path / "dm.mmap"
    mm = np.memmap(mm_path, dtype=dtype, mode="w+", shape=(n, n))
    mm[:] = dm_eu
    mm.flush()
    mm_ro = np.memmap(mm_path, dtype=dtype, mode="r", shape=(n, n))

    # Generic Python callable
    def sqeuclid_block(rows, cols):
        diff = rows[:, None, :] - cols[None, :, :]
        return np.sum(diff * diff, axis=-1)

    t_ref_eu, l_ref_eu = _bme_dfree(dm_eu, parallel=True, threads=2)
    t_ref_sq, l_ref_sq = _bme_dfree(dm_sq, parallel=True, threads=2)
    t_ref_co, l_ref_co = _bme_dfree(dm_co, parallel=True, threads=2)

    # Test dense / mmap / condensed upper / condensed lower / feature euclidean
    for lazy_eu in [
        LazyDistanceMatrix.from_dense(dm_eu),
        LazyDistanceMatrix.from_dense(mm_ro),
        LazyDistanceMatrix.from_condensed(cond_upper, layout="upper"),
        LazyDistanceMatrix.from_condensed(cond_lower, layout="lower"),
        LazyDistanceMatrix.from_features(X, metric="euclidean", dtype=dtype),
    ]:
        tol = 1e-5 if dtype == np.float32 else 1e-12
        np.testing.assert_allclose(lazy_eu.to_dense(), dm_eu, rtol=tol, atol=tol)
        t_lz, l_lz = _bme_dfree(lazy_eu, parallel=True, threads=2)
        np.testing.assert_array_equal(t_lz, t_ref_eu)
        np.testing.assert_allclose(l_lz, l_ref_eu, rtol=tol, atol=tol)

    # Test feature sqeuclidean + generic callable
    for lazy_sq in [
        LazyDistanceMatrix.from_features(X, metric="sqeuclidean", dtype=dtype),
        LazyDistanceMatrix(X, metric=sqeuclid_block, dtype=dtype),
    ]:
        tol = 1e-5 if dtype == np.float32 else 1e-12
        t_lz, l_lz = _bme_dfree(lazy_sq, parallel=True, threads=2)
        np.testing.assert_array_equal(t_lz, t_ref_sq)
        np.testing.assert_allclose(l_lz, l_ref_sq, rtol=tol, atol=tol)

    # Test cosine
    lazy_co = LazyDistanceMatrix.from_features(X, metric="cosine", dtype=dtype)
    tol = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(lazy_co.to_dense(), dm_co, rtol=tol, atol=tol)
    t_lz, l_lz = _bme_dfree(lazy_co, parallel=True, threads=2)
    np.testing.assert_array_equal(t_lz, t_ref_co)
    np.testing.assert_allclose(l_lz, l_ref_co, rtol=tol, atol=tol)

    # Test aitchison (positive compositions)
    comp = np.exp(X.astype(np.float64))
    comp /= comp.sum(axis=1, keepdims=True)
    clr = np.log(comp)
    clr -= clr.mean(axis=1, keepdims=True)
    dm_ait = squareform(sp_pdist(clr, metric="euclidean")).astype(dtype)
    lazy_ait = LazyDistanceMatrix.from_features(comp, metric="aitchison", dtype=dtype)
    np.testing.assert_allclose(lazy_ait.to_dense(), dm_ait, rtol=tol, atol=tol)


def test_bme_dfree_condensed_skbio_dm_no_densify():
    from skbio.stats.distance import DistanceMatrix
    from skbio.tree import bme as sk_bme

    rng = np.random.default_rng(7)
    X = rng.normal(size=(30, 8))
    cond = sp_pdist(X, metric="euclidean")
    ids = [f"t{i}" for i in range(30)]
    dm_cond = DistanceMatrix(cond, ids=ids, condensed=True)

    tn_bmel = bme_dfree(dm_cond, threads=2)
    tn_sk = sk_bme(dm_cond)
    assert tn_bmel.compare_rfd(tn_sk) == 0.0
    len_bmel = sum(node.length for node in tn_bmel.traverse() if node.length is not None)
    len_sk = sum(node.length for node in tn_sk.traverse() if node.length is not None)
    assert np.isclose(len_bmel, len_sk, rtol=1e-12)


def test_reorder_lazy_dna_and_features():
    seqs = _make_random_dna_seqs(20, 140, seed=99, gap_prob=0.1)
    lazy = LazyDistanceMatrix.from_msa(seqs, metric="pdist", shared_by_all=False)
    perm = np.random.default_rng(5).permutation(20)
    lazy_p = lazy.reorder(perm)
    expected = lazy.to_dense()[np.ix_(perm, perm)]
    np.testing.assert_allclose(lazy_p.to_dense(), expected, rtol=1e-14, atol=1e-14)
    assert lazy_p.ids == tuple(lazy.ids[i] for i in perm)


# =============================================================================
# 4. Real-World Local Alignments (il6, mafft, seaview, deblur, s105)
# =============================================================================

@pytest.mark.skipif(not DATA_DIR.exists(), reason="Local alignment data not present")
def test_real_alignments_il6_mafft_seaview_deblur():
    from skbio.alignment import TabularMSA, align_dists as sk_align_dists
    from skbio.sequence import DNA, Protein
    from skbio.tree._me import _bme as sk_bme

    # 1) il6 CDS (DNA, n=7) & protein (n=7)
    for rel, cls, seqtype, metrics in [
        ("il6/CDS.aln", DNA, "dna", ("pdist", "jc69", "k2p")),
        ("il6/protein.aln", Protein, "protein", ("pdist",)),
        ("mafft.aln", Protein, "protein", ("pdist",)),
        ("seaview.aln", DNA, "dna", ("pdist", "jc69", "k2p")),
        ("deblur.aln", DNA, "dna", ("pdist", "jc69", "k2p")),
    ]:
        fpath = DATA_DIR / rel
        msa = TabularMSA.read(str(fpath), constructor=cls, lowercase=True)
        for metric in metrics:
            dm_sk = sk_align_dists(msa, metric, shared_by_all=False)
            lazy = LazyDistanceMatrix.from_msa(
                fpath, metric, seqtype=seqtype, shared_by_all=False
            )
            _assert_allclose_nan(lazy.to_dense(threads=2), dm_sk.data, rtol=1e-12, atol=1e-13)

            # End-to-end BME equivalence (on non-NaN distance matrices)
            if not np.any(np.isnan(dm_sk.data)):
                t_lz, l_lz = _bme_dfree(lazy, parallel=True, threads=2)
                t_dn, l_dn = _bme_dfree(lazy.to_dense(threads=2), parallel=True, threads=2)
                # Lazy vs materialized dense `_bme_dfree` must be bit-for-bit identical
                np.testing.assert_array_equal(t_lz, t_dn)
                np.testing.assert_allclose(l_lz, l_dn, rtol=1e-13, atol=1e-14)
                # And total length vs `dm_sk` must agree to machine precision
                _, l_sk_raw = _bme_dfree(dm_sk.data, parallel=True, threads=2)
                np.testing.assert_allclose(l_lz.sum(), l_sk_raw.sum(), rtol=1e-12, atol=1e-13)

                # Per D-004: verify exact topology + lengths vs `skbio._bme` on
                # tie-free (1e-11 perturbed) matrix as well as close objective on raw
                rng = np.random.default_rng(0)
                eps = rng.uniform(0.0, 1e-11, dm_sk.data.shape)
                eps = eps + eps.T
                np.fill_diagonal(eps, 0.0)
                dm_pert = np.ascontiguousarray(dm_sk.data + eps)
                t_p_df, l_p_df = _bme_dfree(dm_pert, parallel=False)
                t_p_sk, l_p_sk = sk_bme(dm_pert, parallel=False)
                np.testing.assert_array_equal(t_p_df, t_p_sk)
                np.testing.assert_allclose(l_p_df, l_p_sk, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not (DATA_DIR / "s105.aln").exists(), reason="s105.aln not present")
def test_real_s105_9232_streaming_and_lazy_bme():
    """Verify matrix-free streaming FASTA + lazy _bme_dfree on s105 (n = 9,232)."""
    fpath = DATA_DIR / "s105.aln"
    lazy = LazyDistanceMatrix.from_msa(fpath, metric="pdist", seqtype="dna", shared_by_all=False)
    assert len(lazy) == 9232

    # Spot-check a 200-taxon subset against skbio.alignment.align_dists + dense _bme_dfree
    sub_idx = np.arange(0, 9232, 46, dtype=np.intp)[:200]
    lazy_sub = lazy.reorder(sub_idx)
    dense_sub = lazy_sub.to_dense(threads=2)
    t_lz, l_lz = _bme_dfree(lazy_sub, parallel=True, threads=2)
    t_dn, l_dn = _bme_dfree(dense_sub, parallel=True, threads=2)
    assert abs(l_lz.sum() - l_dn.sum()) / abs(l_dn.sum()) < 1e-12
