# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False

"""Cython kernels for Phase 3 Step 1: Delta-Free Exact BNNI (O(n) memory).

Maintains only `ad2[2, N]` and `ad3[4, N]` (6N floats total, zero O(n^2) `adm`),
supporting both dense 2D `ndarray` inputs (zero-copy fast path) and matrix-free
`LazyDistanceMatrix` providers (tiled matvec path, <= 16 MiB scratch).

All NNI gains and total tree length are accumulated in `float64` to prevent
`float32` cycling (mirroring the `scikit-bio` f6c40e00 safeguard).
"""

from cython cimport floating
from cython.parallel cimport prange
from libc.string cimport memmove, memset, memcpy

cdef extern from *:
    """
    #ifdef _OPENMP
        #include <omp.h>
        static inline int _bnni_get_max_threads(void) { return omp_get_max_threads(); }
        static inline int _bnni_get_thread_num(void) { return omp_get_thread_num(); }
    #else
        static inline int _bnni_get_max_threads(void) { return 1; }
        static inline int _bnni_get_thread_num(void) { return 0; }
    #endif
    """
    int _bnni_get_max_threads() noexcept nogil
    int _bnni_get_thread_num() noexcept nogil


def get_num_threads():
    return _bnni_get_max_threads()


def calc_sizes_deeps(
    Py_ssize_t[:, ::1] tree,
    Py_ssize_t[::1] order,
    Py_ssize_t[::1] sizes,
    Py_ssize_t[::1] deeps,
):
    """Compute `sizes` and `deeps` in O(n) from `tree` and `order`."""
    cdef Py_ssize_t n = tree.shape[0]
    cdef Py_ssize_t i, node, lft
    with nogil:
        for i in range(n - 1, -1, -1):
            node = order[i]
            lft = tree[node, 0]
            if lft:
                sizes[node] = sizes[lft] + sizes[tree[node, 1]] + 1
            else:
                sizes[node] = 1
        deeps[0] = 0
        for i in range(1, n):
            node = order[i]
            deeps[node] = deeps[tree[node, 2]] + 1


def preorder_tree(
    Py_ssize_t[:, ::1] tree,
    Py_ssize_t[::1] order,
    Py_ssize_t[::1] index,
    Py_ssize_t[::1] stack,
):
    """Build `order` and inverse `index` in O(n) via iterative preorder traversal."""
    cdef Py_ssize_t n = tree.shape[0]
    cdef Py_ssize_t sp = 1, pos = 0, u, lft
    with nogil:
        stack[0] = 0
        while sp > 0:
            sp -= 1
            u = stack[sp]
            order[pos] = u
            index[u] = pos
            pos += 1
            lft = tree[u, 0]
            if lft:
                stack[sp] = tree[u, 1]
                sp += 1
                stack[sp] = lft
                sp += 1


def swap_branches_bnni(
    Py_ssize_t target,
    Py_ssize_t side,
    Py_ssize_t[:, ::1] tree,
    Py_ssize_t[::1] order,
    Py_ssize_t[::1] index,
    Py_ssize_t[::1] stack,
    Py_ssize_t[::1] sizes,
    Py_ssize_t[::1] deeps,
):
    """Swap `tree[target, side]` with `tree[target, 3]` in place (exact skbio layout).

    Updates `tree`, `order`, `index`, `sizes`, and `deeps` in O(size(parent)) time.
    """
    cdef Py_ssize_t c1, c2, p, s, ip, sp, u, lft, d, i
    cdef Py_ssize_t sz_s, sz_c1

    with nogil:
        c1 = tree[target, side]
        c2 = tree[target, 1 - side]
        p = tree[target, 2]
        s = tree[target, 3]

        # Update parent/child/sibling links
        if tree[p, 0] == s:
            tree[p, 0] = c1
        else:
            tree[p, 1] = c1
        tree[target, side] = s
        tree[target, 3] = c1

        tree[c1, 2] = p
        tree[c1, 3] = target
        tree[s, 2] = target
        tree[s, 3] = c2
        tree[c2, 3] = s

        # Update size of `target`
        sz_s = sizes[s]
        sz_c1 = sizes[c1]
        sizes[target] += sz_s - sz_c1

        # Rebuild preorder, index, and deeps inside clade `p`
        ip = index[p]
        sp = 1
        stack[0] = p
        i = ip
        while sp > 0:
            sp -= 1
            u = stack[sp]
            order[i] = u
            index[u] = i
            if u != p:
                deeps[u] = deeps[tree[u, 2]] + 1
            i += 1
            lft = tree[u, 0]
            if lft:
                stack[sp] = tree[u, 1]
                sp += 1
                stack[sp] = lft
                sp += 1


def bal_lengths_d2_f64(
    floating[::1] lens,
    const floating[:, ::1] ad2,
    const Py_ssize_t[:, ::1] tree,
):
    """Compute exact balanced branch lengths from `ad2` alone; return float64 sum."""
    cdef Py_ssize_t n = tree.shape[0]
    cdef Py_ssize_t node, left, sib
    cdef double val, total = 0.0
    cdef const floating* ad2l = &ad2[0, 0]
    cdef const floating* ad2u = &ad2[1, 0]

    with nogil:
        for node in range(1, n):
            left = tree[node, 0]
            sib = tree[node, 3]
            if left == 0:
                val = 0.5 * (
                    <double>ad2l[node] + <double>ad2u[node] - <double>ad2u[sib]
                )
            else:
                val = 0.5 * (
                    <double>ad2u[node]
                    + <double>ad2l[node]
                    - <double>ad2u[sib]
                    - <double>ad2l[left]
                )
            lens[node] = <floating>val
            total += val
        left = tree[0, 0]
        val = 0.5 * (
            <double>ad2u[left]
            + <double>ad2u[tree[0, 1]]
            - <double>ad2l[left]
        )
        lens[0] = <floating>val
        total += val
    return total


def bal_all_swaps_d23(
    double[::1] gains,
    Py_ssize_t[::1] sides,
    const Py_ssize_t[::1] nodes,
    const floating[:, ::1] ad2,
    const floating[:, ::1] ad3,
    const Py_ssize_t[:, ::1] tree,
    bint parallel=False,
    int num_threads=1,
):
    """Evaluate 4 * (L_before - L_after) for all internal edges using `ad2` and `ad3`."""
    cdef Py_ssize_t nb = nodes.shape[0]
    cdef Py_ssize_t b, v, lft, sib
    cdef double Lcomm, L1, L2
    cdef const floating* ad2l = &ad2[0, 0]
    cdef const floating* ad2u = &ad2[1, 0]
    cdef const floating* ad3_0 = &ad3[0, 0]
    cdef const floating* ad3_1 = &ad3[1, 0]
    cdef const floating* ad3_2 = &ad3[2, 0]
    cdef const floating* ad3_3 = &ad3[3, 0]
    cdef const Py_ssize_t* tree_p = &tree[0, 0]
    cdef const Py_ssize_t* nodes_p = &nodes[0]
    cdef double* gains_p = &gains[0]
    cdef Py_ssize_t* sides_p = &sides[0]

    cdef bint use_par = parallel and (nb >= 100000)

    for b in prange(nb, nogil=True, use_threads_if=use_par, num_threads=num_threads):
        v = nodes_p[b]
        lft = tree_p[v << 2]
        if lft == 0:
            gains_p[b] = 0.0
            continue
        sib = tree_p[(v << 2) + 3]
        Lcomm = <double>ad2u[sib] + <double>ad2l[lft]
        L1 = <double>ad3_0[v] + <double>ad3_3[v]
        L2 = <double>ad3_1[v] + <double>ad3_2[v]
        if L1 >= Lcomm and L2 >= Lcomm:
            gains_p[b] = 0.0
            sides_p[b] = 0
        elif L1 <= L2:
            gains_p[b] = Lcomm - L1
            sides_p[b] = 0
        else:
            gains_p[b] = Lcomm - L2
            sides_p[b] = 1


cdef inline void _accum_taxon_ad23(
    Py_ssize_t n,
    Py_ssize_t leaf_u,
    const floating* dm_k,
    const Py_ssize_t* tree_p,
    const Py_ssize_t* order_p,
    double* adkl,
    double* spine_adku,
    Py_ssize_t* anc_buf,
    double* t_ad2l,
    double* t_ad2u,
    double* t_ad3_0,
    double* t_ad3_1,
    double* t_ad3_2,
    double* t_ad3_3,
    bint compute_ad3,
) noexcept nogil:
    """Compute exact adkl and spine-only adku for one taxon row and accumulate."""
    cdef Py_ssize_t i, node, lft, rgt, u, p, s, aunt, n_anc = 0
    cdef double w = 1.0, u_val, adku_gp

    # 1) Bottom-up adkl (all nodes)
    for i in range(n - 1, -1, -1):
        node = order_p[i]
        lft = tree_p[node << 2]
        rgt = tree_p[(node << 2) + 1]
        if lft == 0:
            adkl[node] = <double>dm_k[rgt]
        else:
            adkl[node] = 0.5 * (adkl[lft] + adkl[rgt])

    # 2) Collect spine from leaf_u up to child of root 0 (O(depth) nodes)
    u = leaf_u
    while u != 0:
        anc_buf[n_anc] = u
        n_anc += 1
        u = tree_p[(u << 2) + 2]

    # 3) Compute adku ONLY along the spine top-down (O(depth) instead of O(n)!)
    u_val = <double>dm_k[0]
    spine_adku[n_anc] = u_val
    for i in range(n_anc - 1, 0, -1):
        u = anc_buf[i]
        s = tree_p[(u << 2) + 3]
        u_val = 0.5 * (u_val + adkl[s])
        spine_adku[i] = u_val

    # 4) Accumulate along spine from leaf_u to root 0
    if compute_ad3:
        for i in range(n_anc):
            u = anc_buf[i]
            s = tree_p[(u << 2) + 3]
            t_ad2l[u] += w * adkl[s]
            t_ad2u[u] += w * spine_adku[i + 1]
            if i + 1 < n_anc:
                p = anc_buf[i + 1]
                aunt = tree_p[(p << 2) + 3]
                adku_gp = spine_adku[i + 2]
                if tree_p[p << 2] == u:
                    t_ad3_0[p] += w * adku_gp
                    t_ad3_2[p] += w * adkl[aunt]
                else:
                    t_ad3_1[p] += w * adku_gp
                    t_ad3_3[p] += w * adkl[aunt]
            w *= 0.5
    else:
        for i in range(n_anc):
            u = anc_buf[i]
            s = tree_p[(u << 2) + 3]
            t_ad2l[u] += w * adkl[s]
            t_ad2u[u] += w * spine_adku[i + 1]
            w *= 0.5


def bal_init_ad2_ad3_dense(
    const floating[:, ::1] dm,
    const Py_ssize_t[:, ::1] tree,
    const Py_ssize_t[::1] order,
    floating[:, ::1] ad2,
    floating[:, ::1] ad3,
    double[:, :, ::1] thr_acc,
    double[:, ::1] thr_adkl,
    double[:, ::1] thr_adku,
    Py_ssize_t[:, ::1] thr_anc_buf,
    Py_ssize_t[::1] leaf_nodes,
    bint parallel=False,
    int num_threads=1,
    bint compute_ad3=True,
):
    """Initialize exact `ad2` (and optionally `ad3`) from dense `dm` in O(T * n) RAM.

    `thr_acc` has shape `(n_thr, 6, N)` when `compute_ad3=True`, or `(n_thr, 2, N)`
    when `compute_ad3=False`.
    """
    cdef Py_ssize_t n = tree.shape[0]
    cdef Py_ssize_t m = dm.shape[0]
    cdef Py_ssize_t n_thr = thr_acc.shape[0]
    cdef Py_ssize_t n_ch = thr_acc.shape[1]
    cdef Py_ssize_t i, idx, u, tax, tid, t, n_leaves = 0
    cdef const Py_ssize_t* tree_p = &tree[0, 0]
    cdef const Py_ssize_t* order_p = &order[0]
    cdef Py_ssize_t* ln_p = &leaf_nodes[0]
    cdef const floating* dm_0 = &dm[0, 0]
    cdef double* acc_0 = &thr_acc[0, 0, 0]
    cdef double* adkl_0 = &thr_adkl[0, 0]
    cdef double* adku_0 = &thr_adku[0, 0]
    cdef Py_ssize_t* anc_0 = &thr_anc_buf[0, 0]
    cdef double* t_base
    cdef double s0, s1, s2, s3, s4, s5
    cdef Py_ssize_t stride_c = n_ch * n

    with nogil:
        for i in range(1, n):
            u = order_p[i]
            if tree_p[u << 2] == 0:
                ln_p[n_leaves] = u
                n_leaves += 1
        memset(acc_0, 0, <size_t>(n_thr * stride_c) * sizeof(double))

    for idx in prange(
        n_leaves,
        nogil=True,
        schedule="static",
        use_threads_if=parallel,
        num_threads=num_threads,
    ):
        tid = _bnni_get_thread_num() if parallel else 0
        u = ln_p[idx]
        tax = tree_p[(u << 2) + 1]
        t_base = acc_0 + tid * stride_c
        _accum_taxon_ad23(
            n,
            u,
            dm_0 + tax * m,
            tree_p,
            order_p,
            adkl_0 + tid * n,
            adku_0 + tid * n,
            anc_0 + tid * n,
            t_base,
            t_base + n,
            t_base + 2 * n if compute_ad3 else NULL,
            t_base + 3 * n if compute_ad3 else NULL,
            t_base + 4 * n if compute_ad3 else NULL,
            t_base + 5 * n if compute_ad3 else NULL,
            compute_ad3,
        )

    # Deterministic reduction across thread accumulators into ad2 (and ad3)
    with nogil:
        ad2[0, 0] = <floating>0.0
        ad2[1, 0] = <floating>0.0
        if compute_ad3:
            ad3[0, 0] = <floating>0.0
            ad3[1, 0] = <floating>0.0
            ad3[2, 0] = <floating>0.0
            ad3[3, 0] = <floating>0.0
            for u in range(1, n):
                s0 = s1 = s2 = s3 = s4 = s5 = 0.0
                for t in range(n_thr):
                    t_base = acc_0 + t * stride_c
                    s0 += t_base[u]
                    s1 += t_base[n + u]
                    s2 += t_base[2 * n + u]
                    s3 += t_base[3 * n + u]
                    s4 += t_base[4 * n + u]
                    s5 += t_base[5 * n + u]
                ad2[0, u] = <floating>s0
                ad2[1, u] = <floating>s1
                ad3[0, u] = <floating>s2
                ad3[1, u] = <floating>s3
                ad3[2, u] = <floating>s4
                ad3[3, u] = <floating>s5
        else:
            for u in range(1, n):
                s0 = s1 = 0.0
                for t in range(n_thr):
                    t_base = acc_0 + t * stride_c
                    s0 += t_base[u]
                    s1 += t_base[n + u]
                ad2[0, u] = <floating>s0
                ad2[1, u] = <floating>s1


def bal_init_ad2_ad3_tile(
    const floating[:, ::1] dm_tile,
    const Py_ssize_t[::1] tile_leaf_nodes,
    Py_ssize_t n_tile,
    const Py_ssize_t[:, ::1] tree,
    const Py_ssize_t[::1] order,
    double[:, :, ::1] thr_acc,
    double[:, ::1] thr_adkl,
    double[:, ::1] thr_adku,
    Py_ssize_t[:, ::1] thr_anc_buf,
    bint parallel=False,
    int num_threads=1,
    bint compute_ad3=True,
):
    """Accumulate a tile of rows from `LazyDistanceMatrix` into `thr_acc`."""
    cdef Py_ssize_t n = tree.shape[0]
    cdef Py_ssize_t m = dm_tile.shape[1]
    cdef Py_ssize_t n_ch = thr_acc.shape[1]
    cdef Py_ssize_t idx, tid
    cdef const Py_ssize_t* tree_p = &tree[0, 0]
    cdef const Py_ssize_t* order_p = &order[0]
    cdef const Py_ssize_t* tln_p = &tile_leaf_nodes[0]
    cdef const floating* tile_0 = &dm_tile[0, 0]
    cdef double* acc_0 = &thr_acc[0, 0, 0]
    cdef double* adkl_0 = &thr_adkl[0, 0]
    cdef double* adku_0 = &thr_adku[0, 0]
    cdef Py_ssize_t* anc_0 = &thr_anc_buf[0, 0]
    cdef double* t_base
    cdef Py_ssize_t stride_c = n_ch * n

    for idx in prange(
        n_tile,
        nogil=True,
        schedule="static",
        use_threads_if=parallel,
        num_threads=num_threads,
    ):
        tid = _bnni_get_thread_num() if parallel else 0
        t_base = acc_0 + tid * stride_c
        _accum_taxon_ad23(
            n,
            tln_p[idx],
            tile_0 + idx * m,
            tree_p,
            order_p,
            adkl_0 + tid * n,
            adku_0 + tid * n,
            anc_0 + tid * n,
            t_base,
            t_base + n,
            t_base + 2 * n if compute_ad3 else NULL,
            t_base + 3 * n if compute_ad3 else NULL,
            t_base + 4 * n if compute_ad3 else NULL,
            t_base + 5 * n if compute_ad3 else NULL,
            compute_ad3,
        )


def bal_init_ad2_ad3_finalize(
    const double[:, :, ::1] thr_acc,
    floating[:, ::1] ad2,
    floating[:, ::1] ad3,
    bint compute_ad3=True,
):
    """Reduce `thr_acc` into `ad2` (and optionally `ad3`) after tiled lazy accumulation."""
    cdef Py_ssize_t n_thr = thr_acc.shape[0]
    cdef Py_ssize_t n_ch = thr_acc.shape[1]
    cdef Py_ssize_t n = ad2.shape[1]
    cdef Py_ssize_t u, t
    cdef const double* acc_0 = &thr_acc[0, 0, 0]
    cdef const double* t_base
    cdef double s0, s1, s2, s3, s4, s5
    cdef Py_ssize_t stride_c = n_ch * n

    with nogil:
        ad2[0, 0] = <floating>0.0
        ad2[1, 0] = <floating>0.0
        if compute_ad3:
            ad3[0, 0] = <floating>0.0
            ad3[1, 0] = <floating>0.0
            ad3[2, 0] = <floating>0.0
            ad3[3, 0] = <floating>0.0
            for u in range(1, n):
                s0 = s1 = s2 = s3 = s4 = s5 = 0.0
                for t in range(n_thr):
                    t_base = acc_0 + t * stride_c
                    s0 += t_base[u]
                    s1 += t_base[n + u]
                    s2 += t_base[2 * n + u]
                    s3 += t_base[3 * n + u]
                    s4 += t_base[4 * n + u]
                    s5 += t_base[5 * n + u]
                ad2[0, u] = <floating>s0
                ad2[1, u] = <floating>s1
                ad3[0, u] = <floating>s2
                ad3[1, u] = <floating>s3
                ad3[2, u] = <floating>s4
                ad3[3, u] = <floating>s5
        else:
            for u in range(1, n):
                s0 = s1 = 0.0
                for t in range(n_thr):
                    t_base = acc_0 + t * stride_c
                    s0 += t_base[u]
                    s1 += t_base[n + u]
                ad2[0, u] = <floating>s0
                ad2[1, u] = <floating>s1


# =============================================================================
# Exact Delta-Free Single-Swap Update of (ad2, ad3)
# =============================================================================


cdef inline Py_ssize_t _collect_clade_signed_weights(
    Py_ssize_t root_u,
    double sign_val,
    const Py_ssize_t* tree_p,
    const Py_ssize_t* order_p,
    const Py_ssize_t* index_p,
    const Py_ssize_t* sizes_p,
    const Py_ssize_t* deeps_p,
    const double* npots_p,
    Py_ssize_t* out_tax,
    double* out_w,
    Py_ssize_t start_pos,
) noexcept nogil:
    """Collect leaf taxa & signed balanced weights (+w or -w) in clade `root_u`."""
    cdef Py_ssize_t i0 = index_p[root_u]
    cdef Py_ssize_t i1 = i0 + sizes_p[root_u]
    cdef Py_ssize_t d0 = deeps_p[root_u]
    cdef Py_ssize_t pos = start_pos
    cdef Py_ssize_t i, u
    for i in range(i0, i1):
        u = order_p[i]
        if tree_p[u << 2] == 0:
            out_tax[pos] = tree_p[(u << 2) + 1]
            out_w[pos] = sign_val * npots_p[deeps_p[u] - d0]
            pos += 1
    return pos


def bal_bnni_swap_prep(
    Py_ssize_t v,
    Py_ssize_t side,
    const Py_ssize_t[:, ::1] tree,
    const Py_ssize_t[::1] order,
    const Py_ssize_t[::1] index,
    const Py_ssize_t[::1] sizes,
    const Py_ssize_t[::1] deeps,
    const double[::1] npots,
    Py_ssize_t[::1] tax_small,
    double[::1] w_small,
    double[::1] w_large_tax,
    Py_ssize_t[::1] anc_nodes,
    Py_ssize_t[::1] cuz_nodes,
):
    """Prepare signed leaf weights for swapping `B = sib(v)` and `C = tree[v, side]`
    BEFORE calling `swap_branches_bnni`.

    Part 1 = B U C (signed: +w_C on C, -w_B on B, so `sum w_BC * D = d(., C) - d(., B)`).
    Part 2 = A U D (signed: +w_A on A, -w_D on D, so `sum w_AD * D = d(., A) - d(., D)`).

    Picks the smaller side `S` (either Part 1 or Part 2) for the matvec rows:
    returns `(small_is_bc, n_small, n_anc)`.
    """
    cdef Py_ssize_t m = (tree.shape[0] + 3) >> 1
    cdef const Py_ssize_t* tree_p = &tree[0, 0]
    cdef const Py_ssize_t* order_p = &order[0]
    cdef const Py_ssize_t* index_p = &index[0]
    cdef const Py_ssize_t* sizes_p = &sizes[0]
    cdef const Py_ssize_t* deeps_p = &deeps[0]
    cdef const double* npots_p = &npots[0]

    cdef Py_ssize_t p = tree_p[(v << 2) + 2]
    cdef Py_ssize_t B = tree_p[(v << 2) + 3]
    cdef Py_ssize_t C = tree_p[(v << 2) + side]
    cdef Py_ssize_t D = tree_p[(v << 2) + (1 - side)]

    cdef Py_ssize_t n_B = (sizes_p[B] + 1) >> 1
    cdef Py_ssize_t n_C = (sizes_p[C] + 1) >> 1
    cdef Py_ssize_t n_BC = n_B + n_C
    cdef Py_ssize_t n_AD = m - n_BC
    cdef bint small_is_bc = n_BC <= n_AD

    cdef Py_ssize_t n_anc = 0
    cdef Py_ssize_t cur = p, anc, cuz, lvl, i, i0, i1, u, d_cuz, pos
    cdef double w_cuz

    cdef Py_ssize_t* ts_p = &tax_small[0]
    cdef double* ws_p = &w_small[0]
    cdef double* wl_p = &w_large_tax[0]
    cdef Py_ssize_t* anc_p = &anc_nodes[0]
    cdef Py_ssize_t* cuz_p = &cuz_nodes[0]

    with nogil:
        # Walk spine from p to 0 to record ancestors and cousins
        while cur != 0:
            anc = tree_p[(cur << 2) + 2]
            cuz = tree_p[(cur << 2) + 3]
            anc_p[n_anc] = anc
            cuz_p[n_anc] = cuz
            n_anc += 1
            cur = anc

        memset(wl_p, 0, <size_t>m * sizeof(double))

        if small_is_bc:
            # Small side = B U C (+w_C on C, -w_B on B)
            pos = _collect_clade_signed_weights(
                C, 1.0, tree_p, order_p, index_p, sizes_p, deeps_p, npots_p, ts_p, ws_p, 0
            )
            pos = _collect_clade_signed_weights(
                B, -1.0, tree_p, order_p, index_p, sizes_p, deeps_p, npots_p, ts_p, ws_p, pos
            )
            # Large side = A U D (+w_A on A, -w_D on D) placed into w_large_tax[0..m-1]
            # Taxon 0 is in A at depth n_anc above p -> weight 2^{-n_anc}
            wl_p[0] = npots_p[n_anc]
            for lvl in range(n_anc):
                cuz = cuz_p[lvl]
                w_cuz = npots_p[lvl + 1]
                d_cuz = deeps_p[cuz]
                i0 = index_p[cuz]
                i1 = i0 + sizes_p[cuz]
                for i in range(i0, i1):
                    u = order_p[i]
                    if tree_p[u << 2] == 0:
                        wl_p[tree_p[(u << 2) + 1]] = w_cuz * npots_p[deeps_p[u] - d_cuz]
            # D gets negative weight -w_D
            d_cuz = deeps_p[D]
            i0 = index_p[D]
            i1 = i0 + sizes_p[D]
            for i in range(i0, i1):
                u = order_p[i]
                if tree_p[u << 2] == 0:
                    wl_p[tree_p[(u << 2) + 1]] = -npots_p[deeps_p[u] - d_cuz]
        else:
            # Small side = A U D (+w_A on A, -w_D on D)
            pos = 0
            ts_p[0] = 0
            ws_p[0] = npots_p[n_anc]
            pos = 1
            for lvl in range(n_anc):
                cuz = cuz_p[lvl]
                w_cuz = npots_p[lvl + 1]
                d_cuz = deeps_p[cuz]
                i0 = index_p[cuz]
                i1 = i0 + sizes_p[cuz]
                for i in range(i0, i1):
                    u = order_p[i]
                    if tree_p[u << 2] == 0:
                        ts_p[pos] = tree_p[(u << 2) + 1]
                        ws_p[pos] = w_cuz * npots_p[deeps_p[u] - d_cuz]
                        pos += 1
            pos = _collect_clade_signed_weights(
                D, -1.0, tree_p, order_p, index_p, sizes_p, deeps_p, npots_p, ts_p, ws_p, pos
            )
            # Large side = B U C (+w_C on C, -w_B on B) into w_large_tax
            d_cuz = deeps_p[C]
            i0 = index_p[C]
            i1 = i0 + sizes_p[C]
            for i in range(i0, i1):
                u = order_p[i]
                if tree_p[u << 2] == 0:
                    wl_p[tree_p[(u << 2) + 1]] = npots_p[deeps_p[u] - d_cuz]
            d_cuz = deeps_p[B]
            i0 = index_p[B]
            i1 = i0 + sizes_p[B]
            for i in range(i0, i1):
                u = order_p[i]
                if tree_p[u << 2] == 0:
                    wl_p[tree_p[(u << 2) + 1]] = -npots_p[deeps_p[u] - d_cuz]

    return (1 if small_is_bc else 0), pos, n_anc


def bal_bnni_matvec_dense(
    const floating[:, ::1] dm,
    const Py_ssize_t[::1] tax_small,
    const double[::1] w_small,
    const double[::1] w_large_tax,
    Py_ssize_t n_small,
    double[::1] out_large_tax,
    double[::1] out_small,
    double[::1] partial_dots,
    bint parallel=False,
    int num_threads=1,
):
    """Single-pass column-sliced dual matvec on dense `dm` in float64:
      out_large_tax[j] = sum_{a=0..n_small-1} w_small[a] * dm[tax_small[a], j]
      out_small[a]     = sum_{j=0..m-1}       w_large_tax[j] * dm[tax_small[a], j]
    """
    cdef Py_ssize_t m = dm.shape[0]
    cdef Py_ssize_t a, j, ta, tid, chunk_sz, t0, t1, a0, a1, a_idx, a_lim
    cdef double wa, w0, w1, w2, w3, v0, v1, v2, v3, wl, d0, d1, d2, d3, dot_a
    cdef const floating* dm_0 = &dm[0, 0]
    cdef const floating* r0
    cdef const floating* r1
    cdef const floating* r2
    cdef const floating* r3
    cdef const Py_ssize_t* ts_p = &tax_small[0]
    cdef const double* ws_p = &w_small[0]
    cdef const double* wl_p = &w_large_tax[0]
    cdef double* ol_p = &out_large_tax[0]
    cdef double* os_p = &out_small[0]
    cdef double* pd_p = &partial_dots[0]

    if n_small <= 0:
        with nogil:
            memset(ol_p, 0, <size_t>m * sizeof(double))
        return

    if not parallel or num_threads <= 1 or n_small * m < 262144 or m < num_threads * 4:
        with nogil:
            r0 = dm_0 + ts_p[0] * m
            w0 = ws_p[0]
            d0 = 0.0
            for j in range(m):
                v0 = <double>r0[j]
                ol_p[j] = w0 * v0
                d0 += wl_p[j] * v0
            os_p[0] = d0

            a_idx = 1
            a_lim = n_small - 3
            while a_idx < a_lim:
                r0 = dm_0 + ts_p[a_idx] * m
                r1 = dm_0 + ts_p[a_idx + 1] * m
                r2 = dm_0 + ts_p[a_idx + 2] * m
                r3 = dm_0 + ts_p[a_idx + 3] * m
                w0 = ws_p[a_idx]
                w1 = ws_p[a_idx + 1]
                w2 = ws_p[a_idx + 2]
                w3 = ws_p[a_idx + 3]
                d0 = d1 = d2 = d3 = 0.0
                for j in range(m):
                    wl = wl_p[j]
                    v0 = <double>r0[j]
                    v1 = <double>r1[j]
                    v2 = <double>r2[j]
                    v3 = <double>r3[j]
                    ol_p[j] += w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3
                    d0 += wl * v0
                    d1 += wl * v1
                    d2 += wl * v2
                    d3 += wl * v3
                os_p[a_idx] = d0
                os_p[a_idx + 1] = d1
                os_p[a_idx + 2] = d2
                os_p[a_idx + 3] = d3
                a_idx += 4

            while a_idx < n_small:
                r0 = dm_0 + ts_p[a_idx] * m
                w0 = ws_p[a_idx]
                d0 = 0.0
                for j in range(m):
                    v0 = <double>r0[j]
                    ol_p[j] += w0 * v0
                    d0 += wl_p[j] * v0
                os_p[a_idx] = d0
                a_idx += 1
    else:
        with nogil:
            chunk_sz = (m + num_threads - 1) // num_threads
            a0 = 0
            while a0 < n_small:
                a1 = a0 + 64
                if a1 > n_small:
                    a1 = n_small

                for tid in prange(num_threads, schedule="static", num_threads=num_threads):
                    t0 = tid * chunk_sz
                    t1 = t0 + chunk_sz
                    if t1 > m:
                        t1 = m
                    if t0 < t1:
                        a_idx = a0
                        if a0 == 0:
                            r0 = dm_0 + ts_p[0] * m
                            w0 = ws_p[0]
                            d0 = 0.0
                            for j in range(t0, t1):
                                v0 = <double>r0[j]
                                ol_p[j] = w0 * v0
                                d0 = d0 + wl_p[j] * v0
                            pd_p[tid * 64] = d0
                            a_idx = 1

                        a_lim = a1 - 3
                        while a_idx < a_lim:
                            r0 = dm_0 + ts_p[a_idx] * m
                            r1 = dm_0 + ts_p[a_idx + 1] * m
                            r2 = dm_0 + ts_p[a_idx + 2] * m
                            r3 = dm_0 + ts_p[a_idx + 3] * m
                            w0 = ws_p[a_idx]
                            w1 = ws_p[a_idx + 1]
                            w2 = ws_p[a_idx + 2]
                            w3 = ws_p[a_idx + 3]
                            d0 = 0.0
                            d1 = 0.0
                            d2 = 0.0
                            d3 = 0.0
                            for j in range(t0, t1):
                                wl = wl_p[j]
                                v0 = <double>r0[j]
                                v1 = <double>r1[j]
                                v2 = <double>r2[j]
                                v3 = <double>r3[j]
                                ol_p[j] += w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3
                                d0 = d0 + wl * v0
                                d1 = d1 + wl * v1
                                d2 = d2 + wl * v2
                                d3 = d3 + wl * v3
                            pd_p[tid * 64 + (a_idx - a0)] = d0
                            pd_p[tid * 64 + (a_idx + 1 - a0)] = d1
                            pd_p[tid * 64 + (a_idx + 2 - a0)] = d2
                            pd_p[tid * 64 + (a_idx + 3 - a0)] = d3
                            a_idx = a_idx + 4

                        while a_idx < a1:
                            r0 = dm_0 + ts_p[a_idx] * m
                            w0 = ws_p[a_idx]
                            d0 = 0.0
                            for j in range(t0, t1):
                                v0 = <double>r0[j]
                                ol_p[j] += w0 * v0
                                d0 = d0 + wl_p[j] * v0
                            pd_p[tid * 64 + (a_idx - a0)] = d0
                            a_idx = a_idx + 1
                    else:
                        for a_idx in range(a0, a1):
                            pd_p[tid * 64 + (a_idx - a0)] = 0.0

                for a_idx in range(a0, a1):
                    dot_a = 0.0
                    for tid in range(num_threads):
                        dot_a += pd_p[tid * 64 + (a_idx - a0)]
                    os_p[a_idx] = dot_a
                a0 = a1


def bal_bnni_matvec_tile(
    const floating[:, ::1] dm_tile,
    Py_ssize_t n_tile,
    bint first_tile,
    const double[::1] w_small_slice,
    const double[::1] w_large_tax,
    double[::1] out_large_tax,
    double[::1] out_small_slice,
    double[::1] partial_dots,
    bint parallel=False,
    int num_threads=1,
):
    """Single-pass column-sliced dual matvec for `LazyDistanceMatrix` tiles."""
    cdef Py_ssize_t m = dm_tile.shape[1]
    cdef Py_ssize_t j, tid, chunk_sz, t0, t1, a0, a1, a_idx, a_lim
    cdef double w0, w1, w2, w3, v0, v1, v2, v3, wl, d0, d1, d2, d3, dot_a
    cdef const floating* tile_0 = &dm_tile[0, 0]
    cdef const floating* r0
    cdef const floating* r1
    cdef const floating* r2
    cdef const floating* r3
    cdef const double* ws_p = &w_small_slice[0]
    cdef const double* wl_p = &w_large_tax[0]
    cdef double* ol_p = &out_large_tax[0]
    cdef double* os_p = &out_small_slice[0]
    cdef double* pd_p = &partial_dots[0]

    if n_tile <= 0:
        if first_tile:
            with nogil:
                memset(ol_p, 0, <size_t>m * sizeof(double))
        return

    if not parallel or num_threads <= 1 or n_tile * m < 32768 or m < num_threads * 4:
        with nogil:
            a_idx = 0
            if first_tile:
                r0 = tile_0
                w0 = ws_p[0]
                d0 = 0.0
                for j in range(m):
                    v0 = <double>r0[j]
                    ol_p[j] = w0 * v0
                    d0 += wl_p[j] * v0
                os_p[0] = d0
                a_idx = 1

            a_lim = n_tile - 3
            while a_idx < a_lim:
                r0 = tile_0 + a_idx * m
                r1 = r0 + m
                r2 = r1 + m
                r3 = r2 + m
                w0 = ws_p[a_idx]
                w1 = ws_p[a_idx + 1]
                w2 = ws_p[a_idx + 2]
                w3 = ws_p[a_idx + 3]
                d0 = d1 = d2 = d3 = 0.0
                for j in range(m):
                    wl = wl_p[j]
                    v0 = <double>r0[j]
                    v1 = <double>r1[j]
                    v2 = <double>r2[j]
                    v3 = <double>r3[j]
                    ol_p[j] += w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3
                    d0 += wl * v0
                    d1 += wl * v1
                    d2 += wl * v2
                    d3 += wl * v3
                os_p[a_idx] = d0
                os_p[a_idx + 1] = d1
                os_p[a_idx + 2] = d2
                os_p[a_idx + 3] = d3
                a_idx += 4

            while a_idx < n_tile:
                r0 = tile_0 + a_idx * m
                w0 = ws_p[a_idx]
                d0 = 0.0
                for j in range(m):
                    v0 = <double>r0[j]
                    ol_p[j] += w0 * v0
                    d0 += wl_p[j] * v0
                os_p[a_idx] = d0
                a_idx += 1
    else:
        with nogil:
            chunk_sz = (m + num_threads - 1) // num_threads
            a0 = 0
            while a0 < n_tile:
                a1 = a0 + 64
                if a1 > n_tile:
                    a1 = n_tile

                for tid in prange(num_threads, schedule="static", num_threads=num_threads):
                    t0 = tid * chunk_sz
                    t1 = t0 + chunk_sz
                    if t1 > m:
                        t1 = m
                    if t0 < t1:
                        a_idx = a0
                        if first_tile and a0 == 0:
                            r0 = tile_0
                            w0 = ws_p[0]
                            d0 = 0.0
                            for j in range(t0, t1):
                                v0 = <double>r0[j]
                                ol_p[j] = w0 * v0
                                d0 = d0 + wl_p[j] * v0
                            pd_p[tid * 64] = d0
                            a_idx = 1

                        a_lim = a1 - 3
                        while a_idx < a_lim:
                            r0 = tile_0 + a_idx * m
                            r1 = r0 + m
                            r2 = r1 + m
                            r3 = r2 + m
                            w0 = ws_p[a_idx]
                            w1 = ws_p[a_idx + 1]
                            w2 = ws_p[a_idx + 2]
                            w3 = ws_p[a_idx + 3]
                            d0 = 0.0
                            d1 = 0.0
                            d2 = 0.0
                            d3 = 0.0
                            for j in range(t0, t1):
                                wl = wl_p[j]
                                v0 = <double>r0[j]
                                v1 = <double>r1[j]
                                v2 = <double>r2[j]
                                v3 = <double>r3[j]
                                ol_p[j] += w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3
                                d0 = d0 + wl * v0
                                d1 = d1 + wl * v1
                                d2 = d2 + wl * v2
                                d3 = d3 + wl * v3
                            pd_p[tid * 64 + (a_idx - a0)] = d0
                            pd_p[tid * 64 + (a_idx + 1 - a0)] = d1
                            pd_p[tid * 64 + (a_idx + 2 - a0)] = d2
                            pd_p[tid * 64 + (a_idx + 3 - a0)] = d3
                            a_idx = a_idx + 4

                        while a_idx < a1:
                            r0 = tile_0 + a_idx * m
                            w0 = ws_p[a_idx]
                            d0 = 0.0
                            for j in range(t0, t1):
                                v0 = <double>r0[j]
                                ol_p[j] += w0 * v0
                                d0 = d0 + wl_p[j] * v0
                            pd_p[tid * 64 + (a_idx - a0)] = d0
                            a_idx = a_idx + 1
                    else:
                        for a_idx in range(a0, a1):
                            pd_p[tid * 64 + (a_idx - a0)] = 0.0

                for a_idx in range(a0, a1):
                    dot_a = 0.0
                    for tid in range(num_threads):
                        dot_a += pd_p[tid * 64 + (a_idx - a0)]
                    os_p[a_idx] = dot_a
                a0 = a1


cdef inline void _prop_clade_diff(
    Py_ssize_t root_u,
    const Py_ssize_t* tree_p,
    const Py_ssize_t* order_p,
    const Py_ssize_t* index_p,
    const Py_ssize_t* sizes_p,
    const double* tax_diff,
    double* node_diff,
) noexcept nogil:
    """Propagate leaf differences bottom-up within clade `root_u`."""
    cdef Py_ssize_t i0 = index_p[root_u]
    cdef Py_ssize_t i1 = i0 + sizes_p[root_u]
    cdef Py_ssize_t i, u, lft
    for i in range(i1 - 1, i0 - 1, -1):
        u = order_p[i]
        lft = tree_p[u << 2]
        if lft == 0:
            node_diff[u] = tax_diff[tree_p[(u << 2) + 1]]
        else:
            node_diff[u] = 0.5 * (node_diff[lft] + node_diff[tree_p[(u << 2) + 1]])


def bal_bnni_swap_finish(
    Py_ssize_t v,
    Py_ssize_t side,
    bint small_is_bc,
    Py_ssize_t n_small,
    Py_ssize_t n_anc,
    const Py_ssize_t[::1] tax_small,
    const double[::1] out_large_tax,
    const double[::1] out_small,
    const Py_ssize_t[::1] anc_nodes,
    const Py_ssize_t[::1] cuz_nodes,
    const Py_ssize_t[:, ::1] tree,
    const Py_ssize_t[::1] order,
    const Py_ssize_t[::1] index,
    const Py_ssize_t[::1] sizes,
    const Py_ssize_t[::1] deeps,
    const double[::1] npots,
    floating[:, ::1] ad2,
    floating[:, ::1] ad3,
    double[::1] tax_diff_buf,
    double[::1] node_diff,
    double[::1] anc_diff_u,
):
    """Apply exact Delta-Free update to `ad2` and `ad3` BEFORE `swap_branches_bnni`.

    Uses the pre-swap tree topology (where `B = sib(v)`, `C = tree[v, side]`,
    `D = tree[v, 1 - side]`, `p = tree[v, 2]`), leaving `ad2` and `ad3` in their
    exact post-swap state ready for `swap_branches_bnni(v, side, ...)`.
    """
    cdef const Py_ssize_t* tree_p = &tree[0, 0]
    cdef const Py_ssize_t* order_p = &order[0]
    cdef const Py_ssize_t* index_p = &index[0]
    cdef const Py_ssize_t* sizes_p = &sizes[0]
    cdef const Py_ssize_t* deeps_p = &deeps[0]
    cdef const double* npots_p = &npots[0]
    cdef const Py_ssize_t* anc_p = &anc_nodes[0]
    cdef const Py_ssize_t* cuz_p = &cuz_nodes[0]

    cdef floating* ad2l = &ad2[0, 0]
    cdef floating* ad2u = &ad2[1, 0]
    cdef floating* ad3_0 = &ad3[0, 0]
    cdef floating* ad3_1 = &ad3[1, 0]
    cdef floating* ad3_2 = &ad3[2, 0]
    cdef floating* ad3_3 = &ad3[3, 0]

    cdef double* td_p = &tax_diff_buf[0]
    cdef double* nd_p = &node_diff[0]
    cdef double* au_p = &anc_diff_u[0]

    cdef Py_ssize_t p = tree_p[(v << 2) + 2]
    cdef Py_ssize_t B = tree_p[(v << 2) + 3]
    cdef Py_ssize_t C = tree_p[(v << 2) + side]
    cdef Py_ssize_t D = tree_p[(v << 2) + (1 - side)]

    cdef Py_ssize_t i, i0, i1, u, lft, rgt, d0, h, lvl, cur, anc, cuz, gp, aunt
    cdef double dAB, dCD, dAC, dAD, dBC, dBD
    cdef double o0, o1, o2, o3, w, d_gp, d_aunt
    cdef const double* cb_tax
    cdef const double* ad_tax

    with nogil:
        # Map matvec outputs to:
        #   cb_tax[j] = d(j, C) - d(j, B) for j in A U D
        #   ad_tax[j] = d(j, A) - d(j, D) for j in B U C
        if small_is_bc:
            cb_tax = &out_large_tax[0]
            for i in range(n_small):
                td_p[tax_small[i]] = out_small[i]
            ad_tax = td_p
        else:
            ad_tax = &out_large_tax[0]
            for i in range(n_small):
                td_p[tax_small[i]] = out_small[i]
            cb_tax = td_p

        # Propagate node_diff bottom-up in D, B, C, and every cousin clade of p
        _prop_clade_diff(D, tree_p, order_p, index_p, sizes_p, cb_tax, nd_p)
        _prop_clade_diff(B, tree_p, order_p, index_p, sizes_p, ad_tax, nd_p)
        _prop_clade_diff(C, tree_p, order_p, index_p, sizes_p, ad_tax, nd_p)
        for lvl in range(n_anc):
            _prop_clade_diff(cuz_p[lvl], tree_p, order_p, index_p, sizes_p, cb_tax, nd_p)

        # Top-down spine propagation for anc_diff_u[lvl] = d(anc_nodes[lvl]^U, C) - d(anc_nodes[lvl]^U, B)
        # anc_nodes[n_anc - 1] == 0 (root); anc_nodes[0] == par(p)
        if n_anc > 0:
            au_p[n_anc - 1] = cb_tax[0]
            for lvl in range(n_anc - 2, -1, -1):
                au_p[lvl] = 0.5 * (au_p[lvl + 1] + nd_p[cuz_p[lvl + 1]])

        # ---------------------------------------------------------------------
        # Region 1: Swap edge (v, p) and its 4 incident subtrees A, B, C, D
        # ---------------------------------------------------------------------
        dAB = <double>ad2u[B]
        dCD = <double>ad2l[C]
        if side == 0:
            dAC = <double>ad3_0[v]
            dAD = <double>ad3_1[v]
            dBC = <double>ad3_2[v]
            dBD = <double>ad3_3[v]
            ad3_0[v] = <floating>dAB
            ad3_1[v] = <floating>dAD
            ad3_2[v] = <floating>dBC
            ad3_3[v] = <floating>dCD
        else:
            dAD = <double>ad3_0[v]
            dAC = <double>ad3_1[v]
            dBD = <double>ad3_2[v]
            dBC = <double>ad3_3[v]
            ad3_0[v] = <floating>dAD
            ad3_1[v] = <floating>dAB
            ad3_2[v] = <floating>dCD
            ad3_3[v] = <floating>dBC

        ad2u[v] = <floating>(0.5 * (dAB + dAD))
        ad2l[v] = ad2l[C] = <floating>(0.5 * (dBC + dCD))
        ad2u[C] = <floating>dAC
        ad2l[B] = ad2l[D] = <floating>dBD
        ad2u[B] = <floating>(0.5 * (dAB + dBC))
        ad2u[D] = <floating>(0.5 * (dAD + dCD))

        # Update p's own ad3[:, p] (for p's children v and C) if p != 0
        if p != 0:
            d_gp = au_p[0]
            d_aunt = nd_p[cuz_p[0]]
            if tree_p[p << 2] == v:
                # v is left child of p, B->C is right child of p
                ad3_0[p] = <floating>(<double>ad3_0[p] - 0.5 * d_gp)
                ad3_2[p] = <floating>(<double>ad3_2[p] - 0.5 * d_aunt)
                ad3_1[p] = <floating>(<double>ad3_1[p] + d_gp)
                ad3_3[p] = <floating>(<double>ad3_3[p] + d_aunt)
            else:
                # B->C is left child of p, v is right child of p
                ad3_1[p] = <floating>(<double>ad3_1[p] - 0.5 * d_gp)
                ad3_3[p] = <floating>(<double>ad3_3[p] - 0.5 * d_aunt)
                ad3_0[p] = <floating>(<double>ad3_0[p] + d_gp)
                ad3_2[p] = <floating>(<double>ad3_2[p] + d_aunt)

        # ---------------------------------------------------------------------
        # Region 2: Strictly inside D (delta(D^U) = -0.25 * (C - B))
        # ---------------------------------------------------------------------
        lft = tree_p[D << 2]
        if lft != 0:
            rgt = tree_p[(D << 2) + 1]
            ad3_0[D] = <floating>(<double>ad3_0[D] + 0.5 * nd_p[lft])
            ad3_1[D] = <floating>(<double>ad3_1[D] + 0.5 * nd_p[rgt])
            ad3_2[D] = <floating>(<double>ad3_2[D] - nd_p[lft])
            ad3_3[D] = <floating>(<double>ad3_3[D] - nd_p[rgt])

            d0 = deeps_p[D]
            i0 = index_p[D] + 1
            i1 = index_p[D] + sizes_p[D]
            for i in range(i0, i1):
                u = order_p[i]
                h = deeps_p[u] - d0
                w = npots_p[h + 1]
                ad2u[u] = <floating>(<double>ad2u[u] - w * nd_p[u])
                lft = tree_p[u << 2]
                if lft != 0:
                    rgt = tree_p[(u << 2) + 1]
                    ad3_0[u] = <floating>(<double>ad3_0[u] - w * nd_p[lft])
                    ad3_1[u] = <floating>(<double>ad3_1[u] - w * nd_p[rgt])

        # ---------------------------------------------------------------------
        # Region 3: Strictly inside B (delta(B^U) = -0.25 * (A - D))
        # ---------------------------------------------------------------------
        lft = tree_p[B << 2]
        if lft != 0:
            rgt = tree_p[(B << 2) + 1]
            o0 = <double>ad3_0[B]
            o1 = <double>ad3_1[B]
            o2 = <double>ad3_2[B]
            o3 = <double>ad3_3[B]
            ad3_0[B] = <floating>(o2 + 0.5 * nd_p[lft])
            ad3_1[B] = <floating>(o3 + 0.5 * nd_p[rgt])
            ad3_2[B] = <floating>(o0 - nd_p[lft])
            ad3_3[B] = <floating>(o1 - nd_p[rgt])

            d0 = deeps_p[B]
            i0 = index_p[B] + 1
            i1 = index_p[B] + sizes_p[B]
            for i in range(i0, i1):
                u = order_p[i]
                h = deeps_p[u] - d0
                w = npots_p[h + 1]
                ad2u[u] = <floating>(<double>ad2u[u] - w * nd_p[u])
                lft = tree_p[u << 2]
                if lft != 0:
                    rgt = tree_p[(u << 2) + 1]
                    ad3_0[u] = <floating>(<double>ad3_0[u] - w * nd_p[lft])
                    ad3_1[u] = <floating>(<double>ad3_1[u] - w * nd_p[rgt])

        # ---------------------------------------------------------------------
        # Region 4: Strictly inside C (delta(C^U) = +0.25 * (A - D))
        # ---------------------------------------------------------------------
        lft = tree_p[C << 2]
        if lft != 0:
            rgt = tree_p[(C << 2) + 1]
            o0 = <double>ad3_0[C]
            o1 = <double>ad3_1[C]
            o2 = <double>ad3_2[C]
            o3 = <double>ad3_3[C]
            ad3_0[C] = <floating>(o2 + nd_p[lft])
            ad3_1[C] = <floating>(o3 + nd_p[rgt])
            ad3_2[C] = <floating>(o0 - 0.5 * nd_p[lft])
            ad3_3[C] = <floating>(o1 - 0.5 * nd_p[rgt])

            d0 = deeps_p[C]
            i0 = index_p[C] + 1
            i1 = index_p[C] + sizes_p[C]
            for i in range(i0, i1):
                u = order_p[i]
                h = deeps_p[u] - d0
                w = npots_p[h + 1]
                ad2u[u] = <floating>(<double>ad2u[u] + w * nd_p[u])
                lft = tree_p[u << 2]
                if lft != 0:
                    rgt = tree_p[(u << 2) + 1]
                    ad3_0[u] = <floating>(<double>ad3_0[u] + w * nd_p[lft])
                    ad3_1[u] = <floating>(<double>ad3_1[u] + w * nd_p[rgt])

        # ---------------------------------------------------------------------
        # Region 5: Strictly inside A (spine above p + cousin clades)
        # ---------------------------------------------------------------------
        cur = p
        for lvl in range(n_anc):
            anc = anc_p[lvl]
            cuz = cuz_p[lvl]
            w = npots_p[lvl + 2]

            ad2u[cur] = <floating>(<double>ad2u[cur] + w * au_p[lvl])
            ad2l[cur] = ad2l[cuz] = <floating>(<double>ad2l[cuz] + w * nd_p[cuz])

            if anc != 0:
                d_gp = au_p[lvl + 1]
                d_aunt = nd_p[cuz_p[lvl + 1]]
                if tree_p[anc << 2] == cur:
                    ad3_0[anc] = <floating>(<double>ad3_0[anc] + w * d_gp)
                    ad3_2[anc] = <floating>(<double>ad3_2[anc] + w * d_aunt)
                else:
                    ad3_1[anc] = <floating>(<double>ad3_1[anc] + w * d_gp)
                    ad3_3[anc] = <floating>(<double>ad3_3[anc] + w * d_aunt)

            lft = tree_p[cuz << 2]
            if lft != 0:
                rgt = tree_p[(cuz << 2) + 1]
                ad3_2[cuz] = <floating>(<double>ad3_2[cuz] + w * nd_p[lft])
                ad3_3[cuz] = <floating>(<double>ad3_3[cuz] + w * nd_p[rgt])

                d0 = deeps_p[cuz]
                i0 = index_p[cuz] + 1
                i1 = index_p[cuz] + sizes_p[cuz]
                for i in range(i0, i1):
                    u = order_p[i]
                    h = deeps_p[u] - d0
                    w = npots_p[lvl + h + 2]
                    ad2u[u] = <floating>(<double>ad2u[u] + w * nd_p[u])
                    lft = tree_p[u << 2]
                    if lft != 0:
                        rgt = tree_p[(u << 2) + 1]
                        ad3_0[u] = <floating>(<double>ad3_0[u] + w * nd_p[lft])
                        ad3_1[u] = <floating>(<double>ad3_1[u] + w * nd_p[rgt])

            cur = anc
