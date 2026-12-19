# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False

"""Cython kernels for Phase 3 Steps 2 & 3:
  - Option B: Heavy-Light Exact Unbounded BSPR in O(n log n) RAM and O(n^2) time/round
  - Option A: Radius-r Bounded BSPR (both inside Heavy-Light and directly on sparse Delta_R)

Zero O(n^2) `adm` matrix! Uses:
  - Pass 1 (Sethi-Ullman Heavy-Light Bottom-Up): evaluates all spine moves in O(n log n) RAM
    and strictly 1x leaf-row read (O(n^2) time).
  - Pass 2 (Preorder Top-Down `row_up` + Disjoint-Pair Matvec): evaluates all intra-clade
    downward moves in strictly O(n) RAM and exact m*(m-1)/2 pair reads (O(n^2) time).
  - Direct sparse Delta_R search: evaluates all radius-r moves directly on Phase 2's
    open-addressing hash table in O(C_R * n) time with zero distance-matrix reads.

All objective accumulations (`dl`, `d_ap`, `w`, `dv1_sub`, `dv2_sub`, total `L`) use
`float64` regardless of input `dm` dtype (`float32`/`float64`).
"""

from cython cimport floating
from cython.parallel cimport prange
from libc.stdint cimport uint64_t
from libc.string cimport memcpy, memset

cdef extern from *:
    """
    #ifdef _OPENMP
        #include <omp.h>
        static inline int _bspr_get_max_threads(void) { return omp_get_max_threads(); }
        static inline int _bspr_get_thread_num(void) { return omp_get_thread_num(); }
    #else
        static inline int _bspr_get_max_threads(void) { return 1; }
        static inline int _bspr_get_thread_num(void) { return 0; }
    #endif
    """
    int _bspr_get_max_threads() noexcept nogil
    int _bspr_get_thread_num() noexcept nogil


def get_num_threads():
    return _bspr_get_max_threads()


# =============================================================================
# Shared tree rewiring & preorder utilities (matching merged skbio layout)
# =============================================================================


def spr_apply(
    Py_ssize_t prune,
    Py_ssize_t prune_dir,
    Py_ssize_t regraft,
    Py_ssize_t[:, ::1] tree,
    Py_ssize_t[::1] order,
    Py_ssize_t[::1] stack,
    bint rebuild_order=True,
):
    """Apply an SPR move in place preserving taxon 0 at row 0, then rebuild `order`."""
    cdef Py_ssize_t par, sib, gp, ps, sl, sr, link, ep, es, l0, r0
    cdef Py_ssize_t k, i, curr, u, v, s_curr, s_next, s_after, sp, pos, lft

    with nogil:
        if prune_dir == 0:
            par = tree[prune, 2]
            sib = tree[prune, 3]

            if par != 0:
                gp = tree[par, 2]
                ps = tree[par, 3]
                tree[sib, 2] = gp
                tree[sib, 3] = ps
                tree[ps, 3] = sib
                if tree[gp, 0] == par:
                    tree[gp, 0] = sib
                else:
                    tree[gp, 1] = sib
                link = par
            else:
                sl = tree[sib, 0]
                sr = tree[sib, 1]
                tree[0, 0] = sl
                tree[0, 1] = sr
                tree[sl, 2] = 0
                tree[sr, 2] = 0
                link = sib

            if regraft != 0:
                ep = tree[regraft, 2]
                es = tree[regraft, 3]
                tree[link, 0] = regraft
                tree[link, 1] = prune
                tree[link, 2] = ep
                tree[link, 3] = es
                tree[es, 3] = link
                if tree[ep, 0] == regraft:
                    tree[ep, 0] = link
                else:
                    tree[ep, 1] = link
                tree[regraft, 2] = link
                tree[regraft, 3] = prune
                tree[prune, 2] = link
                tree[prune, 3] = regraft
            else:
                l0 = tree[0, 0]
                r0 = tree[0, 1]
                tree[link, 0] = l0
                tree[link, 1] = r0
                tree[link, 2] = 0
                tree[link, 3] = prune
                tree[l0, 2] = link
                tree[r0, 2] = link
                tree[0, 0] = link
                tree[0, 1] = prune
                tree[prune, 2] = 0
                tree[prune, 3] = link
        else:
            # Up-prune: detach prune^U and regraft onto regraft inside prune's clade
            k = 0
            curr = regraft
            while True:
                stack[k] = curr
                if curr == prune:
                    break
                curr = tree[curr, 2]
                k += 1

            s_curr = tree[stack[0], 3]
            s_next = tree[stack[1], 3]

            u = stack[1]
            tree[prune, 0] = regraft
            tree[prune, 1] = u
            tree[regraft, 2] = prune
            tree[regraft, 3] = u
            tree[u, 2] = prune
            tree[u, 3] = regraft

            for i in range(1, k - 1):
                u = stack[i]
                v = stack[i + 1]
                s_after = tree[v, 3]
                tree[u, 0] = s_curr
                tree[u, 1] = v
                tree[s_curr, 2] = u
                tree[s_curr, 3] = v
                tree[v, 2] = u
                tree[v, 3] = s_curr
                s_curr = s_next
                s_next = s_after

            u = stack[k - 1]
            tree[u, 0] = s_curr
            tree[u, 1] = s_next
            tree[s_curr, 2] = u
            tree[s_curr, 3] = s_next
            tree[s_next, 2] = u
            tree[s_next, 3] = s_curr

        # Rebuild preorder in place (skipped for intermediate moves in batch mode)
        if rebuild_order:
            sp = 1
            pos = 0
            stack[0] = 0
            while sp > 0:
                sp -= 1
                u = stack[sp]
                order[pos] = u
                pos += 1
                lft = tree[u, 0]
                if lft:
                    stack[sp] = tree[u, 1]
                    sp += 1
                    stack[sp] = lft
                    sp += 1


def reindex_preorder(
    Py_ssize_t[:, ::1] tree,
    Py_ssize_t[::1] order,
    Py_ssize_t[:, ::1] tmp_tree,
    Py_ssize_t[::1] index,
):
    """Renumber node IDs in place to match preorder (`order[i] == index[i] == i`)."""
    cdef Py_ssize_t n = tree.shape[0]
    cdef Py_ssize_t i, old, lft
    with nogil:
        for i in range(n):
            index[order[i]] = i
        for i in range(n):
            old = order[i]
            lft = tree[old, 0]
            if lft:
                tmp_tree[i, 0] = index[lft]
                tmp_tree[i, 1] = index[tree[old, 1]]
            else:
                tmp_tree[i, 0] = 0
                tmp_tree[i, 1] = tree[old, 1]
            tmp_tree[i, 2] = index[tree[old, 2]]
            tmp_tree[i, 3] = index[tree[old, 3]]
        memcpy(&tree[0, 0], &tmp_tree[0, 0], <size_t>(n * 4) * sizeof(Py_ssize_t))
        for i in range(n):
            order[i] = i
            index[i] = i


def precompute_ad2_and_dv(
    const floating[:, ::1] ad2,
    const Py_ssize_t[:, ::1] tree,
    const Py_ssize_t[::1] order,
    double[::1] dv1_sub,
    double[::1] dv2_sub,
    Py_ssize_t[::1] sizes,
    Py_ssize_t[::1] deeps,
):
    """Compute `sizes`, `deeps`, `dv1_sub`, `dv2_sub` from `tree` and `order`."""
    cdef Py_ssize_t n = tree.shape[0]
    cdef Py_ssize_t i, u, lft, rgt
    cdef double d_c1_c2
    cdef const floating* ad2l = &ad2[0, 0]
    cdef const floating* ad2u = &ad2[1, 0]
    cdef const Py_ssize_t* tree_p = &tree[0, 0]
    cdef const Py_ssize_t* order_p = &order[0]
    cdef double* dv1_p = &dv1_sub[0]
    cdef double* dv2_p = &dv2_sub[0]
    cdef Py_ssize_t* sizes_p = &sizes[0]
    cdef Py_ssize_t* deeps_p = &deeps[0]

    with nogil:
        for i in range(n - 1, -1, -1):
            u = order_p[i]
            lft = tree_p[u << 2]
            if lft:
                rgt = tree_p[(u << 2) + 1]
                sizes_p[u] = sizes_p[lft] + sizes_p[rgt] + 1
                d_c1_c2 = <double>ad2l[lft]
                dv1_p[u] = <double>ad2u[lft] - d_c1_c2
                dv2_p[u] = <double>ad2u[rgt] - d_c1_c2
            else:
                sizes_p[u] = 1
                dv1_p[u] = 0.0
                dv2_p[u] = 0.0
        deeps_p[0] = 0
        for i in range(1, n):
            u = order_p[i]
            deeps_p[u] = deeps_p[tree_p[(u << 2) + 2]] + 1


# =============================================================================
# Core Hordijk & Gascuel (2005) BSPR DFS primitives (zero `adm`, float64 acc)
# =============================================================================


cdef inline void _bspr_down_row(
    Py_ssize_t start,
    const double* row_p,
    const double* row_s0,
    const double* dv1_p,
    const double* dv2_p,
    double d_ap_init,
    double dl_init,
    double w_init,
    Py_ssize_t step_init,
    Py_ssize_t max_dist,
    Py_ssize_t prune,
    Py_ssize_t prune_dir,
    const Py_ssize_t* tree_p,
    Py_ssize_t* stk_node,
    double* stk_dap,
    double* stk_dl,
    double* stk_w,
    Py_ssize_t* stk_step,
    double* best_dl,
    Py_ssize_t* best_prune,
    Py_ssize_t* best_dir,
    Py_ssize_t* best_reg,
) noexcept nogil:
    """Evaluate downward regraft branches inside clade `start` (optional `max_dist`).

    Tracks `4 * delta_L` in float64. If `max_dist > 0`, stops descending beyond
    regraft distance `step == max_dist`.
    """
    cdef Py_ssize_t sp = 1
    cdef Py_ssize_t v, c1, c2, stp
    cdef double d_ap, dl, w, w_next, base, d_p_c1, d_p_c2, dl1, dl2

    stk_node[0] = start
    stk_dap[0] = d_ap_init
    stk_dl[0] = dl_init
    stk_w[0] = w_init
    stk_step[0] = step_init

    while sp > 0:
        sp -= 1
        v = stk_node[sp]
        d_ap = stk_dap[sp]
        dl = stk_dl[sp]
        w = stk_w[sp]
        stp = stk_step[sp]

        c1 = tree_p[v << 2]
        c2 = tree_p[(v << 2) + 1]
        d_p_c1 = row_p[c1]
        d_p_c2 = row_p[c2]
        base = dl - d_ap

        dl1 = base + dv2_p[v] + d_p_c1 + w * (row_s0[c2] - d_p_c2)
        if dl1 < best_dl[0]:
            best_dl[0] = dl1
            best_prune[0] = prune
            best_dir[0] = prune_dir
            best_reg[0] = c1

        dl2 = base + dv1_p[v] + d_p_c2 + w * (row_s0[c1] - d_p_c1)
        if dl2 < best_dl[0]:
            best_dl[0] = dl2
            best_prune[0] = prune
            best_dir[0] = prune_dir
            best_reg[0] = c2

        if max_dist == 0 or stp < max_dist:
            w_next = 0.5 * w
            if tree_p[c2 << 2]:
                stk_node[sp] = c2
                stk_dap[sp] = 0.5 * (d_ap + d_p_c1)
                stk_dl[sp] = dl2
                stk_w[sp] = w_next
                stk_step[sp] = stp + 1
                sp += 1
            if tree_p[c1 << 2]:
                stk_node[sp] = c1
                stk_dap[sp] = 0.5 * (d_ap + d_p_c2)
                stk_dl[sp] = dl1
                stk_w[sp] = w_next
                stk_step[sp] = stp + 1
                sp += 1


cdef inline void _bspr_spine_ad2(
    Py_ssize_t prune,
    Py_ssize_t par,
    double d_ap_init,
    const double* row_p,
    const double* row_s0,
    const double* dv1_p,
    const double* dv2_p,
    const floating* ad2l,
    const floating* ad2u,
    Py_ssize_t max_dist,
    const Py_ssize_t* tree_p,
    Py_ssize_t* stk_node,
    double* stk_dap,
    double* stk_dl,
    double* stk_w,
    Py_ssize_t* stk_step,
    double* best_dl,
    Py_ssize_t* best_prune,
    Py_ssize_t* best_dir,
    Py_ssize_t* best_reg,
) noexcept nogil:
    """Walk up the spine from `par` to root 0 using ONLY `row_p`, `row_s0`, and `ad2`."""
    cdef Py_ssize_t prev = par, v, cousin
    cdef Py_ssize_t stp = 1
    cdef double d_ap = d_ap_init, dl = 0.0, w = 0.5
    cdef double d_p_v, d_p_c, d_v_c, d_prev_v, d_prev_c, base, dl_c

    while True:
        v = tree_p[(prev << 2) + 2]
        cousin = tree_p[(prev << 2) + 3]

        d_p_v = row_p[v]
        d_p_c = row_p[cousin]
        d_v_c = <double>ad2u[cousin]
        d_prev_v = <double>ad2u[prev]
        d_prev_c = <double>ad2l[prev]
        base = dl - d_ap - d_v_c

        # Choice 1: turn into cousin branch (side subtree v^U)
        dl_c = base + d_prev_v + d_p_c + w * (row_s0[v] - d_p_v)
        if dl_c < best_dl[0]:
            best_dl[0] = dl_c
            best_prune[0] = prune
            best_dir[0] = 0
            best_reg[0] = cousin
        if tree_p[cousin << 2] and (max_dist == 0 or stp < max_dist):
            _bspr_down_row(
                cousin,
                row_p,
                row_s0,
                dv1_p,
                dv2_p,
                0.5 * (d_ap + d_p_v),
                dl_c,
                0.5 * w,
                stp + 1,
                max_dist,
                prune,
                0,
                tree_p,
                stk_node,
                stk_dap,
                stk_dl,
                stk_w,
                stk_step,
                best_dl,
                best_prune,
                best_dir,
                best_reg,
            )

        # Choice 2: continue upward onto branch v (side subtree cousin^L)
        dl = base + d_prev_c + d_p_v + w * (row_s0[cousin] - d_p_c)
        if dl < best_dl[0]:
            best_dl[0] = dl
            best_prune[0] = prune
            best_dir[0] = 0
            best_reg[0] = v

        if v == 0 or (max_dist > 0 and stp >= max_dist):
            break
        d_ap = 0.5 * (d_ap + d_p_c)
        w = 0.5 * w
        prev = v
        stp += 1


# =============================================================================
# Pass 1: Sethi-Ullman Heavy-Light Bottom-Up (strictly <= log2(m)+2 rows, O(n^2) time)
# =============================================================================


cdef inline void _compute_leaf_row_low(
    Py_ssize_t leaf_u,
    Py_ssize_t n,
    const floating* dm_k,
    const Py_ssize_t* tree_p,
    double* row_out,
    Py_ssize_t* anc_buf,
) noexcept nogil:
    """Compute exact `row_low[leaf_u][0..n-1]` for preorder-indexed tree in O(n) time."""
    cdef Py_ssize_t i, lft, cur, n_anc = 0, anc, sib
    cdef double u_val

    # Bottom-up adkl (valid because tree is preorder-indexed: i == order[i])
    for i in range(n - 1, -1, -1):
        lft = tree_p[i << 2]
        if lft == 0:
            row_out[i] = <double>dm_k[tree_p[(i << 2) + 1]]
        else:
            row_out[i] = 0.5 * (row_out[lft] + row_out[tree_p[(i << 2) + 1]])

    # Walk spine from leaf_u up to 0, then compute adku top-down along spine ONLY
    cur = leaf_u
    while cur != 0:
        anc = tree_p[(cur << 2) + 2]
        anc_buf[n_anc] = cur
        n_anc += 1
        cur = anc

    u_val = <double>dm_k[0]
    row_out[0] = u_val
    # anc_buf[n_anc - 1] is child of 0; anc_buf[0] is leaf_u
    for i in range(n_anc - 1, 0, -1):
        cur = anc_buf[i]
        sib = tree_p[(cur << 2) + 3]
        u_val = 0.5 * (u_val + row_out[sib])
        row_out[cur] = u_val


cdef inline void _sethi_ullman_clade(
    Py_ssize_t clade_root,
    Py_ssize_t n,
    Py_ssize_t m,
    const floating* dm_0,
    const floating* tile_0,
    const Py_ssize_t* leaf_to_tile,
    const Py_ssize_t* tree_p,
    const Py_ssize_t* sizes_p,
    const floating* ad2l,
    const floating* ad2u,
    const double* dv1_p,
    const double* dv2_p,
    Py_ssize_t max_dist,
    # Thread-private scratch buffers
    double* row_pool,       # (pool_slots, n)
    Py_ssize_t* rec_node,   # (n,)
    Py_ssize_t* rec_state,  # (n,)
    Py_ssize_t* slot_stk,   # (pool_slots,)
    Py_ssize_t* anc_buf,    # (n,)
    Py_ssize_t* stk_node,
    double* stk_dap,
    double* stk_dl,
    double* stk_w,
    Py_ssize_t* stk_step,
    # Per-internal-parent outputs (indexed by node ID `par`)
    double* best_dls,
    Py_ssize_t* best_prunes,
    Py_ssize_t* best_dirs,
    Py_ssize_t* best_regs,
    # Output buffer to copy final row_low[clade_root] into (NULL to skip)
    double* root_row_out,
) noexcept nogil:
    """Iterative Sethi-Ullman Heavy-Light bottom-up pass inside `clade_root`.

    Visits heavy child FIRST, light child SECOND -> uses strictly <= floor(log2(|clade|)) + 2
    row buffers even on an arbitrarily deep comb tree!
    At every internal node `par != 0` inside the clade, evaluates `_bspr_spine_ad2` for
    both children `lft` and `rgt`.
    """
    cdef Py_ssize_t rsp = 1, ssp = 0, u, st, lft, rgt, heavy, light
    cdef Py_ssize_t s_heavy, s_light, s_lft, s_rgt, i, cl_end
    cdef double* row_l
    cdef double* row_r
    cdef double* row_h
    cdef double* row_lt
    cdef double loc_dl
    cdef Py_ssize_t loc_p, loc_dir, loc_reg
    cdef const floating* dm_row

    rec_node[0] = clade_root
    rec_state[0] = 0

    while rsp > 0:
        u = rec_node[rsp - 1]
        st = rec_state[rsp - 1]
        lft = tree_p[u << 2]

        if lft == 0:
            # Leaf node: compute its row_low into next free pool slot
            rsp -= 1
            s_heavy = ssp
            ssp += 1
            row_h = row_pool + s_heavy * n
            if dm_0 != NULL:
                dm_row = dm_0 + tree_p[(u << 2) + 1] * m
            else:
                dm_row = tile_0 + leaf_to_tile[u] * m
            _compute_leaf_row_low(u, n, dm_row, tree_p, row_h, anc_buf)
            slot_stk[ssp - 1] = s_heavy
            continue

        rgt = tree_p[(u << 2) + 1]
        if sizes_p[lft] >= sizes_p[rgt]:
            heavy = lft
            light = rgt
        else:
            heavy = rgt
            light = lft

        if st == 0:
            rec_state[rsp - 1] = 1
            rec_node[rsp] = heavy
            rec_state[rsp] = 0
            rsp += 1
        elif st == 1:
            rec_state[rsp - 1] = 2
            rec_node[rsp] = light
            rec_state[rsp] = 0
            rsp += 1
        else:
            # Both heavy (slot ssp - 2) and light (slot ssp - 1) are ready!
            rsp -= 1
            s_light = slot_stk[ssp - 1]
            s_heavy = slot_stk[ssp - 2]
            ssp -= 1  # free light slot after combining into heavy slot

            row_h = row_pool + s_heavy * n
            row_lt = row_pool + s_light * n
            if heavy == lft:
                row_l = row_h
                row_r = row_lt
            else:
                row_l = row_lt
                row_r = row_h

            # Evaluate spine moves for down-prune lft and down-prune rgt (u != 0)
            if u != 0:
                loc_dl = best_dls[u]
                loc_p = best_prunes[u]
                loc_dir = best_dirs[u]
                loc_reg = best_regs[u]

                _bspr_spine_ad2(
                    lft, u, <double>ad2l[lft], row_l, row_r,
                    dv1_p, dv2_p, ad2l, ad2u, max_dist, tree_p,
                    stk_node, stk_dap, stk_dl, stk_w, stk_step,
                    &loc_dl, &loc_p, &loc_dir, &loc_reg,
                )
                _bspr_spine_ad2(
                    rgt, u, <double>ad2l[rgt], row_r, row_l,
                    dv1_p, dv2_p, ad2l, ad2u, max_dist, tree_p,
                    stk_node, stk_dap, stk_dl, stk_w, stk_step,
                    &loc_dl, &loc_p, &loc_dir, &loc_reg,
                )

                best_dls[u] = loc_dl
                best_prunes[u] = loc_p
                best_dirs[u] = loc_dir
                best_regs[u] = loc_reg

            # Combine row_low[u] = 0.5 * (row_l + row_r) in place into row_h
            # Only needed for nodes outside u's clade: [0 .. u - 1] and [u + sizes[u] .. n - 1]
            if rsp > 0 or root_row_out != NULL:
                cl_end = u + sizes_p[u]
                for i in range(u):
                    row_h[i] = 0.5 * (row_h[i] + row_lt[i])
                for i in range(cl_end, n):
                    row_h[i] = 0.5 * (row_h[i] + row_lt[i])

    if root_row_out != NULL:
        memcpy(root_row_out, row_pool + slot_stk[0] * n, <size_t>n * sizeof(double))


def hl_bspr_pass1_dense(
    const floating[:, ::1] dm,
    const Py_ssize_t[:, ::1] tree,
    const Py_ssize_t[::1] sizes,
    const floating[:, ::1] ad2,
    const double[::1] dv1_sub,
    const double[::1] dv2_sub,
    Py_ssize_t max_dist,
    # Parallel clade decomposition (precomputed in Python)
    const Py_ssize_t[::1] clade_roots,
    const Py_ssize_t[::1] skel_postorder,
    Py_ssize_t[::1] clade_id_of_node,
    # Scratch buffers
    double[:, :, ::1] thr_row_pools,   # (n_thr, pool_slots, n)
    double[:, ::1] clade_rows,         # (n_clades, n)
    Py_ssize_t[:, ::1] thr_rec_node,
    Py_ssize_t[:, ::1] thr_rec_state,
    Py_ssize_t[:, ::1] thr_slot_stk,
    Py_ssize_t[:, ::1] thr_anc_buf,
    Py_ssize_t[:, ::1] thr_stk_node,
    double[:, ::1] thr_stk_dap,
    double[:, ::1] thr_stk_dl,
    double[:, ::1] thr_stk_w,
    Py_ssize_t[:, ::1] thr_stk_step,
    # Outputs indexed by node ID `par`
    double[::1] best_dls,
    Py_ssize_t[::1] best_prunes,
    Py_ssize_t[::1] best_dirs,
    Py_ssize_t[::1] best_regs,
    bint parallel=False,
    int num_threads=1,
):
    """Pass 1 (dense): Sethi-Ullman Heavy-Light Bottom-Up for all spine moves."""
    cdef Py_ssize_t n = tree.shape[0]
    cdef Py_ssize_t m = dm.shape[0]
    cdef Py_ssize_t n_clades = clade_roots.shape[0]
    cdef Py_ssize_t n_skel = skel_postorder.shape[0]
    cdef Py_ssize_t pool_slots = thr_row_pools.shape[1]
    cdef Py_ssize_t c_idx, tid, i, u, lft, rgt, s_l, s_r, cl_end
    cdef const floating* dm_0 = &dm[0, 0]
    cdef const Py_ssize_t* tree_p = &tree[0, 0]
    cdef const Py_ssize_t* sizes_p = &sizes[0]
    cdef const floating* ad2l = &ad2[0, 0]
    cdef const floating* ad2u = &ad2[1, 0]
    cdef const double* dv1_p = &dv1_sub[0]
    cdef const double* dv2_p = &dv2_sub[0]
    cdef double* pool_0 = &thr_row_pools[0, 0, 0]
    cdef double* crows_0 = &clade_rows[0, 0]
    cdef Py_ssize_t pool_stride = pool_slots * n
    cdef double* bd_p = &best_dls[0]
    cdef Py_ssize_t* bp_p = &best_prunes[0]
    cdef Py_ssize_t* bdir_p = &best_dirs[0]
    cdef Py_ssize_t* br_p = &best_regs[0]
    cdef double* row_l
    cdef double* row_r
    cdef double* row_u
    cdef double loc_dl
    cdef Py_ssize_t loc_p, loc_dir, loc_reg

    if not parallel or n_clades <= 1:
        with nogil:
            _sethi_ullman_clade(
                0, n, m, dm_0, NULL, NULL,
                tree_p, sizes_p, ad2l, ad2u, dv1_p, dv2_p, max_dist,
                pool_0, &thr_rec_node[0, 0], &thr_rec_state[0, 0],
                &thr_slot_stk[0, 0], &thr_anc_buf[0, 0],
                &thr_stk_node[0, 0], &thr_stk_dap[0, 0], &thr_stk_dl[0, 0],
                &thr_stk_w[0, 0], &thr_stk_step[0, 0],
                bd_p, bp_p, bdir_p, br_p, NULL,
            )
        return

    # 1) Parallel Sethi-Ullman across all disjoint clades
    for c_idx in prange(
        n_clades,
        nogil=True,
        schedule="dynamic",
        chunksize=1,
        num_threads=num_threads,
    ):
        tid = _bspr_get_thread_num()
        _sethi_ullman_clade(
            clade_roots[c_idx], n, m, dm_0, NULL, NULL,
            tree_p, sizes_p, ad2l, ad2u, dv1_p, dv2_p, max_dist,
            pool_0 + tid * pool_stride,
            &thr_rec_node[tid, 0], &thr_rec_state[tid, 0],
            &thr_slot_stk[tid, 0], &thr_anc_buf[tid, 0],
            &thr_stk_node[tid, 0], &thr_stk_dap[tid, 0], &thr_stk_dl[tid, 0],
            &thr_stk_w[tid, 0], &thr_stk_step[tid, 0],
            bd_p, bp_p, bdir_p, br_p,
            crows_0 + c_idx * n,
        )

    # 2) Fold upper skeleton bottom-up (only n_clades - 1 nodes!)
    # Each skeleton node reuses its left child's row slot in `clade_rows`!
    with nogil:
        for i in range(n_skel):
            u = skel_postorder[i]
            lft = tree_p[u << 2]
            rgt = tree_p[(u << 2) + 1]
            s_l = clade_id_of_node[lft]
            s_r = clade_id_of_node[rgt]
            row_l = crows_0 + s_l * n
            row_r = crows_0 + s_r * n

            if u != 0:
                loc_dl = bd_p[u]
                loc_p = bp_p[u]
                loc_dir = bdir_p[u]
                loc_reg = br_p[u]

                _bspr_spine_ad2(
                    lft, u, <double>ad2l[lft], row_l, row_r,
                    dv1_p, dv2_p, ad2l, ad2u, max_dist, tree_p,
                    &thr_stk_node[0, 0], &thr_stk_dap[0, 0], &thr_stk_dl[0, 0],
                    &thr_stk_w[0, 0], &thr_stk_step[0, 0],
                    &loc_dl, &loc_p, &loc_dir, &loc_reg,
                )
                _bspr_spine_ad2(
                    rgt, u, <double>ad2l[rgt], row_r, row_l,
                    dv1_p, dv2_p, ad2l, ad2u, max_dist, tree_p,
                    &thr_stk_node[0, 0], &thr_stk_dap[0, 0], &thr_stk_dl[0, 0],
                    &thr_stk_w[0, 0], &thr_stk_step[0, 0],
                    &loc_dl, &loc_p, &loc_dir, &loc_reg,
                )

                bd_p[u] = loc_dl
                bp_p[u] = loc_p
                bdir_p[u] = loc_dir
                br_p[u] = loc_reg

                cl_end = u + sizes_p[u]
                for c_idx in range(u):
                    row_l[c_idx] = 0.5 * (row_l[c_idx] + row_r[c_idx])
                for c_idx in range(cl_end, n):
                    row_l[c_idx] = 0.5 * (row_l[c_idx] + row_r[c_idx])
                clade_id_of_node[u] = s_l


def hl_bspr_pass1_clade_tile(
    Py_ssize_t clade_root,
    const floating[:, ::1] dm_tile,
    const Py_ssize_t[::1] leaf_to_tile,
    const Py_ssize_t[:, ::1] tree,
    const Py_ssize_t[::1] sizes,
    const floating[:, ::1] ad2,
    const double[::1] dv1_sub,
    const double[::1] dv2_sub,
    Py_ssize_t max_dist,
    double[:, ::1] row_pool,
    Py_ssize_t[::1] rec_node,
    Py_ssize_t[::1] rec_state,
    Py_ssize_t[::1] slot_stk,
    Py_ssize_t[::1] anc_buf,
    Py_ssize_t[::1] stk_node,
    double[::1] stk_dap,
    double[::1] stk_dl,
    double[::1] stk_w,
    Py_ssize_t[::1] stk_step,
    double[::1] best_dls,
    Py_ssize_t[::1] best_prunes,
    Py_ssize_t[::1] best_dirs,
    Py_ssize_t[::1] best_regs,
    double[::1] root_row_out,
):
    """Run Sethi-Ullman Pass 1 on one clade whose leaf rows are in `dm_tile`."""
    cdef Py_ssize_t n = tree.shape[0]
    cdef Py_ssize_t m = dm_tile.shape[1]
    with nogil:
        _sethi_ullman_clade(
            clade_root, n, m, NULL, &dm_tile[0, 0], &leaf_to_tile[0],
            &tree[0, 0], &sizes[0], &ad2[0, 0], &ad2[1, 0],
            &dv1_sub[0], &dv2_sub[0], max_dist,
            &row_pool[0, 0], &rec_node[0], &rec_state[0],
            &slot_stk[0], &anc_buf[0],
            &stk_node[0], &stk_dap[0], &stk_dl[0], &stk_w[0], &stk_step[0],
            &best_dls[0], &best_prunes[0], &best_dirs[0], &best_regs[0],
            &root_row_out[0],
        )


def hl_bspr_pass1_skel_combine(
    Py_ssize_t u,
    const Py_ssize_t[:, ::1] tree,
    const Py_ssize_t[::1] sizes,
    const floating[:, ::1] ad2,
    const double[::1] dv1_sub,
    const double[::1] dv2_sub,
    Py_ssize_t max_dist,
    double[::1] row_l,
    double[::1] row_r,
    Py_ssize_t[::1] stk_node,
    double[::1] stk_dap,
    double[::1] stk_dl,
    double[::1] stk_w,
    Py_ssize_t[::1] stk_step,
    double[::1] best_dls,
    Py_ssize_t[::1] best_prunes,
    Py_ssize_t[::1] best_dirs,
    Py_ssize_t[::1] best_regs,
):
    """Combine two precomputed skeleton child rows `row_l`, `row_r` into `row_l`."""
    cdef Py_ssize_t n = tree.shape[0]
    cdef Py_ssize_t lft = tree[u, 0]
    cdef Py_ssize_t rgt = tree[u, 1]
    cdef Py_ssize_t i, cl_end
    cdef double loc_dl = best_dls[u]
    cdef Py_ssize_t loc_p = best_prunes[u]
    cdef Py_ssize_t loc_dir = best_dirs[u]
    cdef Py_ssize_t loc_reg = best_regs[u]
    cdef double* rl = &row_l[0]
    cdef double* rr = &row_r[0]

    with nogil:
        if u != 0:
            _bspr_spine_ad2(
                lft, u, <double>ad2[0, lft], rl, rr,
                &dv1_sub[0], &dv2_sub[0], &ad2[0, 0], &ad2[1, 0], max_dist,
                &tree[0, 0], &stk_node[0], &stk_dap[0], &stk_dl[0],
                &stk_w[0], &stk_step[0],
                &loc_dl, &loc_p, &loc_dir, &loc_reg,
            )
            _bspr_spine_ad2(
                rgt, u, <double>ad2[0, rgt], rr, rl,
                &dv1_sub[0], &dv2_sub[0], &ad2[0, 0], &ad2[1, 0], max_dist,
                &tree[0, 0], &stk_node[0], &stk_dap[0], &stk_dl[0],
                &stk_w[0], &stk_step[0],
                &loc_dl, &loc_p, &loc_dir, &loc_reg,
            )
            best_dls[u] = loc_dl
            best_prunes[u] = loc_p
            best_dirs[u] = loc_dir
            best_regs[u] = loc_reg

            cl_end = u + sizes[u]
            for i in range(u):
                rl[i] = 0.5 * (rl[i] + rr[i])
            for i in range(cl_end, n):
                rl[i] = 0.5 * (rl[i] + rr[i])


# =============================================================================
# Pass 2: Preorder Top-Down `row_up` + Exact Disjoint-Pair Matvec (O(n) RAM, O(m^2) time)
# =============================================================================


def init_row_up_root(
    const floating[::1] dm_row0,
    const Py_ssize_t[:, ::1] tree,
    double[::1] row_up,
):
    """Initialize `row_up[v] = d(0, v^L)` for all v in 1..n-1 from taxon 0 row."""
    cdef Py_ssize_t n = tree.shape[0]
    cdef Py_ssize_t i, lft
    with nogil:
        for i in range(n - 1, -1, -1):
            lft = tree[i, 0]
            if lft == 0:
                row_up[i] = <double>dm_row0[tree[i, 1]]
            else:
                row_up[i] = 0.5 * (row_up[lft] + row_up[tree[i, 1]])
        row_up[0] = 0.0


cdef inline void _pass2_eval_and_update_node(
    Py_ssize_t par,
    const Py_ssize_t* tree_p,
    const Py_ssize_t* sizes_p,
    const floating* ad2u,
    const double* dv1_p,
    const double* dv2_p,
    Py_ssize_t max_dist,
    double* row_up,
    const double* sib_vec,
    Py_ssize_t* stk_node,
    double* stk_dap,
    double* stk_dl,
    double* stk_w,
    Py_ssize_t* stk_step,
    double* best_dls,
    Py_ssize_t* best_prunes,
    Py_ssize_t* best_dirs,
    Py_ssize_t* best_regs,
) noexcept nogil:
    """Evaluate all 4 intra-clade downward moves at `par`, then update `row_up` in place.

    Expects `sib_vec[v] = d(rgt^L, v^L)` for `v in lft` and `d(lft^L, v^L)` for `v in rgt`,
    and `row_up[v] = d(par^U, v^L)` for `v in par`'s clade.
    """
    cdef Py_ssize_t lft = tree_p[par << 2]
    cdef Py_ssize_t rgt = tree_p[(par << 2) + 1]
    cdef Py_ssize_t i, l_end = lft + sizes_p[lft], r_end = rgt + sizes_p[rgt]
    cdef double loc_dl = best_dls[par]
    cdef Py_ssize_t loc_p = best_prunes[par]
    cdef Py_ssize_t loc_dir = best_dirs[par]
    cdef Py_ssize_t loc_reg = best_regs[par]
    cdef double d_par_l = <double>ad2u[lft]
    cdef double d_par_r = <double>ad2u[rgt]

    # 1a: Down-prune lft into rgt clade (row_p = sib_vec[rgt..], row_s0 = row_up[rgt..])
    if tree_p[rgt << 2]:
        _bspr_down_row(
            rgt, sib_vec, row_up, dv1_p, dv2_p,
            d_par_l, 0.0, 0.5, 1, max_dist, lft, 0,
            tree_p, stk_node, stk_dap, stk_dl, stk_w, stk_step,
            &loc_dl, &loc_p, &loc_dir, &loc_reg,
        )
        # 3b: Up-prune par into rgt clade (row_p = row_up, row_s0 = sib_vec)
        _bspr_down_row(
            rgt, row_up, sib_vec, dv1_p, dv2_p,
            d_par_l, 0.0, 0.5, 1, max_dist, par, 1,
            tree_p, stk_node, stk_dap, stk_dl, stk_w, stk_step,
            &loc_dl, &loc_p, &loc_dir, &loc_reg,
        )

    # 2a: Down-prune rgt into lft clade (row_p = sib_vec[lft..], row_s0 = row_up[lft..])
    if tree_p[lft << 2]:
        _bspr_down_row(
            lft, sib_vec, row_up, dv1_p, dv2_p,
            d_par_r, 0.0, 0.5, 1, max_dist, rgt, 0,
            tree_p, stk_node, stk_dap, stk_dl, stk_w, stk_step,
            &loc_dl, &loc_p, &loc_dir, &loc_reg,
        )
        # 3a: Up-prune par into lft clade (row_p = row_up, row_s0 = sib_vec)
        _bspr_down_row(
            lft, row_up, sib_vec, dv1_p, dv2_p,
            d_par_r, 0.0, 0.5, 1, max_dist, par, 1,
            tree_p, stk_node, stk_dap, stk_dl, stk_w, stk_step,
            &loc_dl, &loc_p, &loc_dir, &loc_reg,
        )

    best_dls[par] = loc_dl
    best_prunes[par] = loc_p
    best_dirs[par] = loc_dir
    best_regs[par] = loc_reg

    # Update row_up in place for children lft and rgt
    for i in range(lft, l_end):
        row_up[i] = 0.5 * (row_up[i] + sib_vec[i])
    for i in range(rgt, r_end):
        row_up[i] = 0.5 * (row_up[i] + sib_vec[i])


cdef inline void _pass2_single_node_dense(
    Py_ssize_t par,
    Py_ssize_t m,
    const floating* dm_0,
    const Py_ssize_t* tree_p,
    const Py_ssize_t* sizes_p,
    const Py_ssize_t* deeps_p,
    const double* npots_p,
    const floating* ad2u,
    const double* dv1_p,
    const double* dv2_p,
    Py_ssize_t max_dist,
    double* row_up,
    double* sib_vec,
    Py_ssize_t* l_nodes,
    Py_ssize_t* l_taxa,
    double* l_w,
    Py_ssize_t* r_nodes,
    Py_ssize_t* r_taxa,
    double* r_w,
    Py_ssize_t* stk_node,
    double* stk_dap,
    double* stk_dl,
    double* stk_w,
    Py_ssize_t* stk_step,
    double* best_dls,
    Py_ssize_t* best_prunes,
    Py_ssize_t* best_dirs,
    Py_ssize_t* best_regs,
    bint par_matvec,
    int num_threads,
) noexcept nogil:
    """Compute exact `sib_vec` on `D[lft_leaves, rgt_leaves]` and run Pass 2 on `par`."""
    cdef Py_ssize_t lft = tree_p[par << 2]
    cdef Py_ssize_t rgt = tree_p[(par << 2) + 1]
    cdef Py_ssize_t l_end = lft + sizes_p[lft]
    cdef Py_ssize_t r_end = rgt + sizes_p[rgt]
    cdef Py_ssize_t dl0 = deeps_p[lft]
    cdef Py_ssize_t dr0 = deeps_p[rgt]
    cdef Py_ssize_t nl = 0, nr = 0, i, j, ti, tj
    cdef double wi, acc
    cdef const floating* row_i

    # Collect leaf nodes, taxa, and balanced weights for lft and rgt
    for i in range(lft, l_end):
        if tree_p[i << 2] == 0:
            l_nodes[nl] = i
            l_taxa[nl] = tree_p[(i << 2) + 1]
            l_w[nl] = npots_p[deeps_p[i] - dl0]
            nl += 1
    for j in range(rgt, r_end):
        if tree_p[j << 2] == 0:
            r_nodes[nr] = j
            r_taxa[nr] = tree_p[(j << 2) + 1]
            r_w[nr] = npots_p[deeps_p[j] - dr0]
            nr += 1

    # Rectangular dual matvec over D[lft_leaves, rgt_leaves] (exact nl * nr reads!)
    if not par_matvec or nl * nr < 32768:
        for i in range(nl):
            sib_vec[l_nodes[i]] = 0.0
        for j in range(nr):
            sib_vec[r_nodes[j]] = 0.0
        if nl <= nr:
            for i in range(nl):
                ti = l_taxa[i]
                wi = l_w[i]
                row_i = dm_0 + ti * m
                acc = 0.0
                for j in range(nr):
                    tj = r_taxa[j]
                    sib_vec[r_nodes[j]] += wi * <double>row_i[tj]
                    acc += r_w[j] * <double>row_i[tj]
                sib_vec[l_nodes[i]] = acc
        else:
            for j in range(nr):
                tj = r_taxa[j]
                wi = r_w[j]
                row_i = dm_0 + tj * m
                acc = 0.0
                for i in range(nl):
                    ti = l_taxa[i]
                    sib_vec[l_nodes[i]] += wi * <double>row_i[ti]
                    acc += l_w[i] * <double>row_i[ti]
                sib_vec[r_nodes[j]] = acc
    else:
        for j in prange(nr, nogil=True, schedule="static", num_threads=num_threads):
            row_i = dm_0 + r_taxa[j] * m
            acc = 0.0
            for i in range(nl):
                acc = acc + l_w[i] * <double>row_i[l_taxa[i]]
            sib_vec[r_nodes[j]] = acc
        for i in prange(nl, nogil=True, schedule="static", num_threads=num_threads):
            row_i = dm_0 + l_taxa[i] * m
            acc = 0.0
            for j in range(nr):
                acc = acc + r_w[j] * <double>row_i[r_taxa[j]]
            sib_vec[l_nodes[i]] = acc

    # Bottom-up propagate sib_vec inside lft and rgt
    for i in range(l_end - 1, lft - 1, -1):
        if tree_p[i << 2] != 0:
            sib_vec[i] = 0.5 * (sib_vec[tree_p[i << 2]] + sib_vec[tree_p[(i << 2) + 1]])
    for j in range(r_end - 1, rgt - 1, -1):
        if tree_p[j << 2] != 0:
            sib_vec[j] = 0.5 * (sib_vec[tree_p[j << 2]] + sib_vec[tree_p[(j << 2) + 1]])

    _pass2_eval_and_update_node(
        par, tree_p, sizes_p, ad2u, dv1_p, dv2_p, max_dist,
        row_up, sib_vec, stk_node, stk_dap, stk_dl, stk_w, stk_step,
        best_dls, best_prunes, best_dirs, best_regs,
    )


def hl_bspr_pass2_dense(
    const floating[:, ::1] dm,
    const Py_ssize_t[:, ::1] tree,
    const Py_ssize_t[::1] sizes,
    const Py_ssize_t[::1] deeps,
    const double[::1] npots,
    const floating[:, ::1] ad2,
    const double[::1] dv1_sub,
    const double[::1] dv2_sub,
    Py_ssize_t max_dist,
    const Py_ssize_t[::1] skel_preorder,
    const Py_ssize_t[::1] clade_roots,
    double[::1] row_up,
    double[::1] sib_vec,
    Py_ssize_t[:, ::1] thr_l_nodes,
    Py_ssize_t[:, ::1] thr_l_taxa,
    double[:, ::1] thr_l_w,
    Py_ssize_t[:, ::1] thr_r_nodes,
    Py_ssize_t[:, ::1] thr_r_taxa,
    double[:, ::1] thr_r_w,
    Py_ssize_t[:, ::1] thr_stk_node,
    double[:, ::1] thr_stk_dap,
    double[:, ::1] thr_stk_dl,
    double[:, ::1] thr_stk_w,
    Py_ssize_t[:, ::1] thr_stk_step,
    double[::1] best_dls,
    Py_ssize_t[::1] best_prunes,
    Py_ssize_t[::1] best_dirs,
    Py_ssize_t[::1] best_regs,
    bint parallel=False,
    int num_threads=1,
):
    """Pass 2 (dense): Preorder top-down `row_up` + exact disjoint-pair matvec.

    1) Runs upper skeleton nodes in preorder (with OpenMP-parallel matvec per node).
    2) Runs all disjoint clades in parallel (each clade owns its disjoint slice of
       `row_up[c .. c + sizes[c] - 1]` and `sib_vec[c .. c + sizes[c] - 1]`).
    """
    cdef Py_ssize_t n = tree.shape[0]
    cdef Py_ssize_t m = dm.shape[0]
    cdef Py_ssize_t n_skel = skel_preorder.shape[0]
    cdef Py_ssize_t n_clades = clade_roots.shape[0]
    cdef Py_ssize_t idx, c_idx, par, c_root, c_end, tid

    cdef const floating* dm_0 = &dm[0, 0]
    cdef const Py_ssize_t* tree_p = &tree[0, 0]
    cdef const Py_ssize_t* sizes_p = &sizes[0]
    cdef const Py_ssize_t* deeps_p = &deeps[0]
    cdef const double* npots_p = &npots[0]
    cdef const floating* ad2u = &ad2[1, 0]
    cdef const double* dv1_p = &dv1_sub[0]
    cdef const double* dv2_p = &dv2_sub[0]
    cdef double* ru_p = &row_up[0]
    cdef double* sv_p = &sib_vec[0]
    cdef double* bd_p = &best_dls[0]
    cdef Py_ssize_t* bp_p = &best_prunes[0]
    cdef Py_ssize_t* bdir_p = &best_dirs[0]
    cdef Py_ssize_t* br_p = &best_regs[0]

    if not parallel or n_clades <= 1:
        with nogil:
            for par in range(n):
                if tree_p[par << 2] != 0:
                    _pass2_single_node_dense(
                        par, m, dm_0, tree_p, sizes_p, deeps_p, npots_p,
                        ad2u, dv1_p, dv2_p, max_dist, ru_p, sv_p,
                        &thr_l_nodes[0, 0], &thr_l_taxa[0, 0], &thr_l_w[0, 0],
                        &thr_r_nodes[0, 0], &thr_r_taxa[0, 0], &thr_r_w[0, 0],
                        &thr_stk_node[0, 0], &thr_stk_dap[0, 0], &thr_stk_dl[0, 0],
                        &thr_stk_w[0, 0], &thr_stk_step[0, 0],
                        bd_p, bp_p, bdir_p, br_p, False, 1,
                    )
        return

    # 1) Upper skeleton nodes in preorder (parallel matvec inside each large node)
    with nogil:
        for idx in range(n_skel):
            par = skel_preorder[idx]
            _pass2_single_node_dense(
                par, m, dm_0, tree_p, sizes_p, deeps_p, npots_p,
                ad2u, dv1_p, dv2_p, max_dist, ru_p, sv_p,
                &thr_l_nodes[0, 0], &thr_l_taxa[0, 0], &thr_l_w[0, 0],
                &thr_r_nodes[0, 0], &thr_r_taxa[0, 0], &thr_r_w[0, 0],
                &thr_stk_node[0, 0], &thr_stk_dap[0, 0], &thr_stk_dl[0, 0],
                &thr_stk_w[0, 0], &thr_stk_step[0, 0],
                bd_p, bp_p, bdir_p, br_p, True, num_threads,
            )

    # 2) All disjoint clades in parallel (zero data races on disjoint slices of row_up & sib_vec)
    for c_idx in prange(
        n_clades,
        nogil=True,
        schedule="dynamic",
        chunksize=1,
        num_threads=num_threads,
    ):
        tid = _bspr_get_thread_num()
        c_root = clade_roots[c_idx]
        c_end = c_root + sizes_p[c_root]
        for par in range(c_root, c_end):
            if tree_p[par << 2] != 0:
                _pass2_single_node_dense(
                    par, m, dm_0, tree_p, sizes_p, deeps_p, npots_p,
                    ad2u, dv1_p, dv2_p, max_dist, ru_p, sv_p,
                    &thr_l_nodes[tid, 0], &thr_l_taxa[tid, 0], &thr_l_w[tid, 0],
                    &thr_r_nodes[tid, 0], &thr_r_taxa[tid, 0], &thr_r_w[tid, 0],
                    &thr_stk_node[tid, 0], &thr_stk_dap[tid, 0], &thr_stk_dl[tid, 0],
                    &thr_stk_w[tid, 0], &thr_stk_step[tid, 0],
                    bd_p, bp_p, bdir_p, br_p, False, 1,
                )


def pass2_lazy_prep_node(
    Py_ssize_t par,
    const Py_ssize_t[:, ::1] tree,
    const Py_ssize_t[::1] sizes,
    const Py_ssize_t[::1] deeps,
    const double[::1] npots,
    Py_ssize_t[::1] small_nodes,
    Py_ssize_t[::1] small_taxa,
    double[::1] small_w,
    Py_ssize_t[::1] large_nodes,
    Py_ssize_t[::1] large_taxa,
    double[::1] large_w,
):
    """Collect leaf nodes/taxa/weights for smaller & larger child of `par` (lazy Pass 2)."""
    cdef Py_ssize_t lft = tree[par, 0]
    cdef Py_ssize_t rgt = tree[par, 1]
    cdef Py_ssize_t s_node, l_node, i, s_end, l_end, ds0, dl0, ns = 0, nl = 0
    cdef bint small_is_lft = sizes[lft] <= sizes[rgt]

    if small_is_lft:
        s_node, l_node = lft, rgt
    else:
        s_node, l_node = rgt, lft

    s_end = s_node + sizes[s_node]
    l_end = l_node + sizes[l_node]
    ds0 = deeps[s_node]
    dl0 = deeps[l_node]

    with nogil:
        for i in range(s_node, s_end):
            if tree[i, 0] == 0:
                small_nodes[ns] = i
                small_taxa[ns] = tree[i, 1]
                small_w[ns] = npots[deeps[i] - ds0]
                ns += 1
        for i in range(l_node, l_end):
            if tree[i, 0] == 0:
                large_nodes[nl] = i
                large_taxa[nl] = tree[i, 1]
                large_w[nl] = npots[deeps[i] - dl0]
                nl += 1
    return (1 if small_is_lft else 0), ns, nl


def pass2_lazy_matvec_tile(
    const floating[:, ::1] dm_tile,
    Py_ssize_t n_tile,
    bint first_tile,
    const Py_ssize_t[::1] small_nodes_slice,
    const double[::1] small_w_slice,
    const Py_ssize_t[::1] large_nodes,
    const Py_ssize_t[::1] large_taxa,
    const double[::1] large_w,
    Py_ssize_t n_large,
    double[::1] sib_vec,
):
    """Accumulate one tile of rows from `LazyDistanceMatrix` into `sib_vec`."""
    cdef Py_ssize_t m = dm_tile.shape[1]
    cdef Py_ssize_t i, j
    cdef double wi, acc
    cdef const floating* tile_0 = &dm_tile[0, 0]
    cdef const floating* row_i
    cdef double* sv_p = &sib_vec[0]

    with nogil:
        if first_tile:
            for j in range(n_large):
                sv_p[large_nodes[j]] = 0.0
        for i in range(n_tile):
            wi = small_w_slice[i]
            row_i = tile_0 + i * m
            acc = 0.0
            for j in range(n_large):
                sv_p[large_nodes[j]] += wi * <double>row_i[large_taxa[j]]
                acc += large_w[j] * <double>row_i[large_taxa[j]]
            sv_p[small_nodes_slice[i]] = acc


def pass2_lazy_finish_node(
    Py_ssize_t par,
    const Py_ssize_t[:, ::1] tree,
    const Py_ssize_t[::1] sizes,
    const floating[:, ::1] ad2,
    const double[::1] dv1_sub,
    const double[::1] dv2_sub,
    Py_ssize_t max_dist,
    double[::1] row_up,
    double[::1] sib_vec,
    Py_ssize_t[::1] stk_node,
    double[::1] stk_dap,
    double[::1] stk_dl,
    double[::1] stk_w,
    Py_ssize_t[::1] stk_step,
    double[::1] best_dls,
    Py_ssize_t[::1] best_prunes,
    Py_ssize_t[::1] best_dirs,
    Py_ssize_t[::1] best_regs,
):
    """Bottom-up propagate `sib_vec` on `lft` and `rgt`, evaluate `par`, update `row_up`."""
    cdef Py_ssize_t lft = tree[par, 0]
    cdef Py_ssize_t rgt = tree[par, 1]
    cdef Py_ssize_t l_end = lft + sizes[lft]
    cdef Py_ssize_t r_end = rgt + sizes[rgt]
    cdef Py_ssize_t i
    cdef const Py_ssize_t* tree_p = &tree[0, 0]
    cdef double* sv_p = &sib_vec[0]

    with nogil:
        for i in range(l_end - 1, lft - 1, -1):
            if tree_p[i << 2] != 0:
                sv_p[i] = 0.5 * (sv_p[tree_p[i << 2]] + sv_p[tree_p[(i << 2) + 1]])
        for i in range(r_end - 1, rgt - 1, -1):
            if tree_p[i << 2] != 0:
                sv_p[i] = 0.5 * (sv_p[tree_p[i << 2]] + sv_p[tree_p[(i << 2) + 1]])

        _pass2_eval_and_update_node(
            par, tree_p, &sizes[0], &ad2[1, 0], &dv1_sub[0], &dv2_sub[0], max_dist,
            &row_up[0], sv_p, &stk_node[0], &stk_dap[0], &stk_dl[0],
            &stk_w[0], &stk_step[0],
            &best_dls[0], &best_prunes[0], &best_dirs[0], &best_regs[0],
        )


# =============================================================================
# Direct Sparse Delta_R BSPR Search (zero distance reads on Phase 2 hash table!)
# =============================================================================


cdef uint64_t _HT_EMPTY = <uint64_t>0


cdef inline uint64_t _pack_key(Py_ssize_t u, Py_ssize_t v) noexcept nogil:
    cdef uint64_t lo, hi
    if u < v:
        lo = <uint64_t>u
        hi = <uint64_t>v
    else:
        lo = <uint64_t>v
        hi = <uint64_t>u
    return (lo << 32) | hi


cdef inline uint64_t _hash64(uint64_t x) noexcept nogil:
    x ^= x >> 30
    x *= <uint64_t>0xbf58476d1ce4e5b9ULL
    x ^= x >> 27
    x *= <uint64_t>0x94d049bb133111ebULL
    x ^= x >> 31
    return x


cdef inline double _ht_get_f64(
    const uint64_t* keys,
    const floating* vals,
    uint64_t mask,
    Py_ssize_t u,
    Py_ssize_t v,
) noexcept nogil:
    cdef uint64_t key = _pack_key(u, v)
    cdef uint64_t idx = _hash64(key) & mask
    cdef uint64_t cur
    while True:
        cur = keys[idx]
        if cur == key:
            return <double>vals[idx]
        if cur == _HT_EMPTY:
            return 0.0
        idx = (idx + 1) & mask


cdef inline void _bspr_down_ht(
    Py_ssize_t start,
    Py_ssize_t p_node,
    Py_ssize_t s0_node,
    const uint64_t* keys,
    const floating* vals,
    uint64_t mask,
    const double* dv1_p,
    const double* dv2_p,
    double d_ap_init,
    double dl_init,
    double w_init,
    Py_ssize_t step_init,
    Py_ssize_t max_dist,
    Py_ssize_t prune,
    Py_ssize_t prune_dir,
    const Py_ssize_t* tree_p,
    Py_ssize_t* stk_node,
    double* stk_dap,
    double* stk_dl,
    double* stk_w,
    Py_ssize_t* stk_step,
    double* best_dl,
    Py_ssize_t* best_prune,
    Py_ssize_t* best_dir,
    Py_ssize_t* best_reg,
) noexcept nogil:
    """Evaluate downward regraft branches up to `max_dist` using sparse Delta_R."""
    cdef Py_ssize_t sp = 1
    cdef Py_ssize_t v, c1, c2, stp
    cdef double d_ap, dl, w, w_next, base, d_p_c1, d_p_c2, dl1, dl2

    stk_node[0] = start
    stk_dap[0] = d_ap_init
    stk_dl[0] = dl_init
    stk_w[0] = w_init
    stk_step[0] = step_init

    while sp > 0:
        sp -= 1
        v = stk_node[sp]
        d_ap = stk_dap[sp]
        dl = stk_dl[sp]
        w = stk_w[sp]
        stp = stk_step[sp]

        c1 = tree_p[v << 2]
        c2 = tree_p[(v << 2) + 1]
        d_p_c1 = _ht_get_f64(keys, vals, mask, p_node, c1)
        d_p_c2 = _ht_get_f64(keys, vals, mask, p_node, c2)
        base = dl - d_ap

        dl1 = base + dv2_p[v] + d_p_c1 + w * (_ht_get_f64(keys, vals, mask, s0_node, c2) - d_p_c2)
        if dl1 < best_dl[0]:
            best_dl[0] = dl1
            best_prune[0] = prune
            best_dir[0] = prune_dir
            best_reg[0] = c1

        dl2 = base + dv1_p[v] + d_p_c2 + w * (_ht_get_f64(keys, vals, mask, s0_node, c1) - d_p_c1)
        if dl2 < best_dl[0]:
            best_dl[0] = dl2
            best_prune[0] = prune
            best_dir[0] = prune_dir
            best_reg[0] = c2

        if stp < max_dist:
            w_next = 0.5 * w
            if tree_p[c2 << 2]:
                stk_node[sp] = c2
                stk_dap[sp] = 0.5 * (d_ap + d_p_c1)
                stk_dl[sp] = dl2
                stk_w[sp] = w_next
                stk_step[sp] = stp + 1
                sp += 1
            if tree_p[c1 << 2]:
                stk_node[sp] = c1
                stk_dap[sp] = 0.5 * (d_ap + d_p_c2)
                stk_dl[sp] = dl1
                stk_w[sp] = w_next
                stk_step[sp] = stp + 1
                sp += 1


cdef inline void _bspr_spine_ht(
    Py_ssize_t prune,
    Py_ssize_t par,
    Py_ssize_t s0_node,
    const uint64_t* keys,
    const floating* vals,
    uint64_t mask,
    const double* dv1_p,
    const double* dv2_p,
    const floating* ad2l,
    const floating* ad2u,
    Py_ssize_t max_dist,
    const Py_ssize_t* tree_p,
    Py_ssize_t* stk_node,
    double* stk_dap,
    double* stk_dl,
    double* stk_w,
    Py_ssize_t* stk_step,
    double* best_dl,
    Py_ssize_t* best_prune,
    Py_ssize_t* best_dir,
    Py_ssize_t* best_reg,
) noexcept nogil:
    """Walk up the spine from `par` up to `max_dist` using sparse Delta_R."""
    cdef Py_ssize_t prev = par, v, cousin, stp = 1
    cdef double d_ap = <double>ad2l[prune], dl = 0.0, w = 0.5
    cdef double d_p_v, d_p_c, d_v_c, d_prev_v, d_prev_c, base, dl_c

    while True:
        v = tree_p[(prev << 2) + 2]
        cousin = tree_p[(prev << 2) + 3]

        d_p_v = _ht_get_f64(keys, vals, mask, prune, v)
        d_p_c = _ht_get_f64(keys, vals, mask, prune, cousin)
        d_v_c = <double>ad2u[cousin]
        d_prev_v = <double>ad2u[prev]
        d_prev_c = <double>ad2l[prev]
        base = dl - d_ap - d_v_c

        dl_c = base + d_prev_v + d_p_c + w * (_ht_get_f64(keys, vals, mask, s0_node, v) - d_p_v)
        if dl_c < best_dl[0]:
            best_dl[0] = dl_c
            best_prune[0] = prune
            best_dir[0] = 0
            best_reg[0] = cousin
        if tree_p[cousin << 2] and stp < max_dist:
            _bspr_down_ht(
                cousin, prune, s0_node, keys, vals, mask, dv1_p, dv2_p,
                0.5 * (d_ap + d_p_v), dl_c, 0.5 * w, stp + 1, max_dist,
                prune, 0, tree_p, stk_node, stk_dap, stk_dl, stk_w, stk_step,
                best_dl, best_prune, best_dir, best_reg,
            )

        dl = base + d_prev_c + d_p_v + w * (_ht_get_f64(keys, vals, mask, s0_node, cousin) - d_p_c)
        if dl < best_dl[0]:
            best_dl[0] = dl
            best_prune[0] = prune
            best_dir[0] = 0
            best_reg[0] = v

        if v == 0 or stp >= max_dist:
            break
        d_ap = 0.5 * (d_ap + d_p_c)
        w = 0.5 * w
        prev = v
        stp += 1


def delta_r_bspr_search(
    const uint64_t[::1] keys,
    const floating[::1] vals,
    const floating[:, ::1] ad2,
    const Py_ssize_t[:, ::1] tree,
    const double[::1] dv1_sub,
    const double[::1] dv2_sub,
    const Py_ssize_t[::1] int_nodes,
    Py_ssize_t max_dist,
    Py_ssize_t[:, ::1] thr_stk_node,
    double[:, ::1] thr_stk_dap,
    double[:, ::1] thr_stk_dl,
    double[:, ::1] thr_stk_w,
    Py_ssize_t[:, ::1] thr_stk_step,
    double[::1] best_dls,
    Py_ssize_t[::1] best_prunes,
    Py_ssize_t[::1] best_dirs,
    Py_ssize_t[::1] best_regs,
    bint parallel=False,
    int num_threads=1,
):
    """Evaluate ALL radius-`max_dist` BSPR moves directly on Phase 2's sparse Delta_R!

    Requires Delta_R to store all pairs with `2 <= dist_sub(u, v) <= max_dist + 2`.
    Runs in O(C_R * n) time with zero distance-matrix reads!
    """
    cdef Py_ssize_t n_int = int_nodes.shape[0]
    cdef uint64_t mask = <uint64_t>(keys.shape[0] - 1)
    cdef const uint64_t* kp = &keys[0]
    cdef const floating* vp = &vals[0]
    cdef const floating* ad2l = &ad2[0, 0]
    cdef const floating* ad2u = &ad2[1, 0]
    cdef const Py_ssize_t* tree_p = &tree[0, 0]
    cdef const double* dv1_p = &dv1_sub[0]
    cdef const double* dv2_p = &dv2_sub[0]
    cdef const Py_ssize_t* int_p = &int_nodes[0]
    cdef double* bd_p = &best_dls[0]
    cdef Py_ssize_t* bp_p = &best_prunes[0]
    cdef Py_ssize_t* bdir_p = &best_dirs[0]
    cdef Py_ssize_t* br_p = &best_regs[0]

    cdef Py_ssize_t idx, par, lft, rgt, tid
    cdef double loc_dl
    cdef Py_ssize_t loc_p, loc_dir, loc_reg

    for idx in prange(
        n_int,
        nogil=True,
        schedule="dynamic",
        chunksize=16,
        use_threads_if=parallel,
        num_threads=num_threads,
    ):
        tid = _bspr_get_thread_num() if parallel else 0
        par = int_p[idx]
        lft = tree_p[par << 2]
        rgt = tree_p[(par << 2) + 1]

        loc_dl = 0.0
        loc_p = 0
        loc_dir = 0
        loc_reg = 0

        # 1. Down-prune lft
        if tree_p[rgt << 2]:
            _bspr_down_ht(
                rgt, lft, par, kp, vp, mask, dv1_p, dv2_p,
                <double>ad2u[lft], 0.0, 0.5, 1, max_dist, lft, 0, tree_p,
                &thr_stk_node[tid, 0], &thr_stk_dap[tid, 0], &thr_stk_dl[tid, 0],
                &thr_stk_w[tid, 0], &thr_stk_step[tid, 0],
                &loc_dl, &loc_p, &loc_dir, &loc_reg,
            )
        if par != 0:
            _bspr_spine_ht(
                lft, par, rgt, kp, vp, mask, dv1_p, dv2_p, ad2l, ad2u, max_dist, tree_p,
                &thr_stk_node[tid, 0], &thr_stk_dap[tid, 0], &thr_stk_dl[tid, 0],
                &thr_stk_w[tid, 0], &thr_stk_step[tid, 0],
                &loc_dl, &loc_p, &loc_dir, &loc_reg,
            )

        # 2. Down-prune rgt
        if tree_p[lft << 2]:
            _bspr_down_ht(
                lft, rgt, par, kp, vp, mask, dv1_p, dv2_p,
                <double>ad2u[rgt], 0.0, 0.5, 1, max_dist, rgt, 0, tree_p,
                &thr_stk_node[tid, 0], &thr_stk_dap[tid, 0], &thr_stk_dl[tid, 0],
                &thr_stk_w[tid, 0], &thr_stk_step[tid, 0],
                &loc_dl, &loc_p, &loc_dir, &loc_reg,
            )
        if par != 0:
            _bspr_spine_ht(
                rgt, par, lft, kp, vp, mask, dv1_p, dv2_p, ad2l, ad2u, max_dist, tree_p,
                &thr_stk_node[tid, 0], &thr_stk_dap[tid, 0], &thr_stk_dl[tid, 0],
                &thr_stk_w[tid, 0], &thr_stk_step[tid, 0],
                &loc_dl, &loc_p, &loc_dir, &loc_reg,
            )

        # 3. Up-prune par
        if tree_p[lft << 2]:
            _bspr_down_ht(
                lft, par, rgt, kp, vp, mask, dv1_p, dv2_p,
                <double>ad2u[rgt], 0.0, 0.5, 1, max_dist, par, 1, tree_p,
                &thr_stk_node[tid, 0], &thr_stk_dap[tid, 0], &thr_stk_dl[tid, 0],
                &thr_stk_w[tid, 0], &thr_stk_step[tid, 0],
                &loc_dl, &loc_p, &loc_dir, &loc_reg,
            )
        if tree_p[rgt << 2]:
            _bspr_down_ht(
                rgt, par, lft, kp, vp, mask, dv1_p, dv2_p,
                <double>ad2u[lft], 0.0, 0.5, 1, max_dist, par, 1, tree_p,
                &thr_stk_node[tid, 0], &thr_stk_dap[tid, 0], &thr_stk_dl[tid, 0],
                &thr_stk_w[tid, 0], &thr_stk_step[tid, 0],
                &loc_dl, &loc_p, &loc_dir, &loc_reg,
            )

        bd_p[par] = loc_dl
        bp_p[par] = loc_p
        bdir_p[par] = loc_dir
        br_p[par] = loc_reg
