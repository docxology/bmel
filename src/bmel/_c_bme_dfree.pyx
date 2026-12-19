# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False

"""Cython + OpenMP kernels for Delta-Free Exact Balanced Minimum Evolution (BME).

v0.2 + Phase 1 (`LazyDistanceMatrix` support + native `float32` hygiene):
- Fused Step 1 (top-down `adku`) + Step 2 (`bal_min_branch_d2`) in a single pass.
- Reusable clade-chunk tree partitioning for OpenMP parallelization of:
  * Step 1 bottom-up (`adkl`)
  * Fused Step 1 top-down (`adku`) + Step 2 (`min_branch`) with exact preorder tie-breaking
  * Step 3 fused bottom-up (`d_node` + `ad2u` update) for both external (`s_k == 1`)
    and internal (`s_k > 1`) insertions
  * Step 3 `w_b_tax` leaf-weight population
- Single-pass, 4-way register-blocked, column-sliced OpenMP matvec in Step 3 (`s_k > 1`)
  using O(num_threads) L1-resident partial-dot scratch and zero `memset` overhead.
- Supports both dense 2D `ndarray` (zero-copy fast path) and matrix-free
  `LazyDistanceMatrix` (via 1D row and bounded-tile 2D block kernels sharing the exact
  same `cdef inline` math).
- Typed `<floating>0.5` constants throughout to avoid unintended `float32 -> double`
  promotions in generated C code.
"""

from cython cimport floating
from cython.parallel cimport prange
from libc.math cimport isfinite
from libc.string cimport memmove, memset


cdef extern from *:
    """
    #ifdef _OPENMP
        #include <omp.h>
        static inline int _bmel_get_max_threads(void) { return omp_get_max_threads(); }
        static inline int _bmel_get_thread_num(void) { return omp_get_thread_num(); }
    #else
        static inline int _bmel_get_max_threads(void) { return 1; }
        static inline int _bmel_get_thread_num(void) { return 0; }
    #endif
    """
    int _bmel_get_max_threads() noexcept nogil
    int _bmel_get_thread_num() noexcept nogil


def get_num_threads():
    """Return the maximum number of OpenMP threads available."""
    return _bmel_get_max_threads()


cdef inline void _append_interval_chunks(
    Py_ssize_t istart,
    Py_ssize_t iend,
    Py_ssize_t v_off,
    Py_ssize_t capacity,
    Py_ssize_t* order,
    Py_ssize_t* sizes,
    Py_ssize_t* clade_starts,
    Py_ssize_t* clade_ends,
    Py_ssize_t* clade_voff,
    Py_ssize_t* chunk_bounds,
    Py_ssize_t* trunk_idx,
    Py_ssize_t* trunk_voff,
    Py_ssize_t* n_clades_p,
    Py_ssize_t* n_chunks_p,
    Py_ssize_t* n_trunk_p,
    Py_ssize_t* space_p,
    Py_ssize_t* cur_in_chunk_p,
) noexcept nogil:
    """Partition preorder interval [istart, iend) into balanced clade chunks + upper trunk.

    Every clade [s, e) is a self-contained subtree with size <= capacity.
    Every trunk node has size > capacity (hence guaranteed internal), appended in
    strictly increasing preorder within the interval.
    """
    cdef Py_ssize_t i = istart
    cdef Py_ssize_t sz
    cdef Py_ssize_t n_clades = n_clades_p[0]
    cdef Py_ssize_t n_chunks = n_chunks_p[0]
    cdef Py_ssize_t n_trunk = n_trunk_p[0]
    cdef Py_ssize_t space = space_p[0]
    cdef Py_ssize_t cur_in_chunk = cur_in_chunk_p[0]

    while i < iend:
        sz = sizes[order[i]]
        if sz <= capacity:
            if sz > space and cur_in_chunk > 0:
                chunk_bounds[n_chunks] = n_clades
                n_chunks += 1
                space = capacity
                cur_in_chunk = 0
            clade_starts[n_clades] = i
            clade_ends[n_clades] = i + sz
            clade_voff[n_clades] = v_off
            n_clades += 1
            space -= sz
            cur_in_chunk += 1
            i += sz
        else:
            trunk_idx[n_trunk] = i
            trunk_voff[n_trunk] = v_off
            n_trunk += 1
            i += 1

    n_clades_p[0] = n_clades
    n_chunks_p[0] = n_chunks
    n_trunk_p[0] = n_trunk
    space_p[0] = space
    cur_in_chunk_p[0] = cur_in_chunk


def bal_avgdist_taxon_c(
    Py_ssize_t n,
    Py_ssize_t k,
    const floating[:, ::1] dm,
    floating[:, ::1] adk,
    Py_ssize_t[:, ::1] tree,
    Py_ssize_t[::1] order,
):
    """Step 1 (standalone serial): Compute balanced average distances from taxon k."""
    cdef Py_ssize_t i, node, left, right
    cdef const floating* dm_k = &dm[k, 0]
    cdef floating* adkl = &adk[0, 0]
    cdef floating* adku = &adk[1, 0]

    with nogil:
        for i in range(n - 1, -1, -1):
            node = order[i]
            left = tree[node, 0]
            right = tree[node, 1]
            if left == 0:
                adkl[node] = dm_k[right]
            else:
                adkl[node] = <floating>0.5 * (adkl[left] + adkl[right])
        adku[0] = dm_k[0]
        for i in range(1, n):
            node = order[i]
            adku[node] = <floating>0.5 * (adku[tree[node, 2]] + adkl[tree[node, 3]])


def bal_min_branch_d2(
    Py_ssize_t n,
    floating[::1] lens,
    floating[:, ::1] ad2,
    floating[:, ::1] adk,
    Py_ssize_t[:, ::1] tree,
    Py_ssize_t[::1] order,
):
    """Step 2 (standalone serial): Find branch with minimum balanced length change."""
    cdef Py_ssize_t i, node, parent, sib
    cdef Py_ssize_t min_i = 0
    cdef floating length
    cdef floating min_len = <floating>0.0

    cdef floating* ad2l = &ad2[0, 0]
    cdef floating* ad2u = &ad2[1, 0]
    cdef floating* adkl = &adk[0, 0]
    cdef floating* adku = &adk[1, 0]

    with nogil:
        lens[0] = <floating>0.0
        for i in range(1, n):
            node = order[i]
            parent = tree[node, 2]
            sib = tree[node, 3]
            length = lens[parent] + (
                ad2u[sib] + adkl[node] - ad2l[node] - adku[parent]
            )
            lens[node] = length
            if length < min_len:
                min_len = length
                min_i = i

    return min_i


cdef inline Py_ssize_t _bal_step12_fused_ptr(
    Py_ssize_t n,
    const floating* dm_k,
    floating* ad2l,
    floating* ad2u,
    floating* adkl,
    floating* adku,
    floating* lens_p,
    Py_ssize_t* tree_p,
    Py_ssize_t* order_p,
    Py_ssize_t* sizes_p,
    Py_ssize_t tree_par_th,
    Py_ssize_t num_threads,
    Py_ssize_t chunk_factor,
    Py_ssize_t* cs_p,
    Py_ssize_t* ce_p,
    Py_ssize_t* cv_p,
    Py_ssize_t* cb_p,
    Py_ssize_t* ti_p,
    Py_ssize_t* tv_p,
    Py_ssize_t* cmi_p,
    floating* cml_p,
) noexcept nogil:
    cdef Py_ssize_t i, j, t, node, base, left, right, parent, sib, icla, ichu, idx
    cdef Py_ssize_t min_i = 0
    cdef Py_ssize_t c_min_i
    cdef floating length, min_len = <floating>0.0, c_min_len
    cdef Py_ssize_t capacity, n_clades, n_chunks, n_trunk, space, cur_in_chunk, enc

    if num_threads <= 1 or n < tree_par_th:
        # --- Serial fused path ---
        for i in range(n - 1, -1, -1):
            node = order_p[i]
            base = node << 2
            left = tree_p[base]
            right = tree_p[base + 1]
            if left == 0:
                adkl[node] = dm_k[right]
            else:
                adkl[node] = <floating>0.5 * (adkl[left] + adkl[right])

        adku[0] = dm_k[0]
        lens_p[0] = <floating>0.0
        for i in range(1, n):
            node = order_p[i]
            base = node << 2
            parent = tree_p[base + 2]
            sib = tree_p[base + 3]
            adku[node] = <floating>0.5 * (adku[parent] + adkl[sib])
            length = lens_p[parent] + (
                ad2u[sib] + adkl[node] - ad2l[node] - adku[parent]
            )
            lens_p[node] = length
            if length < min_len:
                min_len = length
                min_i = i
    else:
        # --- Clade-chunk parallel fused path ---
        enc = num_threads * chunk_factor
        capacity = (n + enc - 1) // enc
        if capacity < 128:
            capacity = 128

        cb_p[0] = 0
        n_clades = 0
        n_chunks = 1
        n_trunk = 0
        space = capacity
        cur_in_chunk = 0

        _append_interval_chunks(
            1, n, 0, capacity, order_p, sizes_p,
            cs_p, ce_p, cv_p, cb_p, ti_p, tv_p,
            &n_clades, &n_chunks, &n_trunk, &space, &cur_in_chunk,
        )
        if cur_in_chunk > 0:
            cb_p[n_chunks] = n_clades
        else:
            n_chunks -= 1

        # 1) Parallel bottom-up `adkl` inside every clade chunk
        for ichu in prange(n_chunks, schedule="dynamic", num_threads=num_threads):
            for icla in range(cb_p[ichu], cb_p[ichu + 1]):
                for j in range(ce_p[icla] - 1, cs_p[icla] - 1, -1):
                    node = order_p[j]
                    base = node << 2
                    left = tree_p[base]
                    right = tree_p[base + 1]
                    if left == 0:
                        adkl[node] = dm_k[right]
                    else:
                        adkl[node] = <floating>0.5 * (adkl[left] + adkl[right])

        # Finish tiny upper trunk bottom-up + root
        for t in range(n_trunk - 1, -1, -1):
            node = order_p[ti_p[t]]
            base = node << 2
            adkl[node] = <floating>0.5 * (adkl[tree_p[base]] + adkl[tree_p[base + 1]])
        adkl[0] = <floating>0.5 * (adkl[tree_p[0]] + adkl[tree_p[1]])

        # 2) Top-down `adku` + `lens` on tiny upper trunk
        adku[0] = dm_k[0]
        lens_p[0] = <floating>0.0
        for t in range(n_trunk):
            idx = ti_p[t]
            node = order_p[idx]
            base = node << 2
            parent = tree_p[base + 2]
            sib = tree_p[base + 3]
            adku[node] = <floating>0.5 * (adku[parent] + adkl[sib])
            length = lens_p[parent] + (
                ad2u[sib] + adkl[node] - ad2l[node] - adku[parent]
            )
            lens_p[node] = length
            if length < min_len:
                min_len = length
                min_i = idx

        # 3) Parallel fused top-down `adku` + `lens` + chunk minimum
        for ichu in prange(n_chunks, schedule="dynamic", num_threads=num_threads):
            c_min_i = -1
            c_min_len = <floating>0.0
            for icla in range(cb_p[ichu], cb_p[ichu + 1]):
                for j in range(cs_p[icla], ce_p[icla]):
                    node = order_p[j]
                    base = node << 2
                    parent = tree_p[base + 2]
                    sib = tree_p[base + 3]
                    adku[node] = <floating>0.5 * (adku[parent] + adkl[sib])
                    length = lens_p[parent] + (
                        ad2u[sib] + adkl[node] - ad2l[node] - adku[parent]
                    )
                    lens_p[node] = length
                    if c_min_i < 0 or length < c_min_len:
                        c_min_len = length
                        c_min_i = j
            cmi_p[ichu] = c_min_i
            cml_p[ichu] = c_min_len

        # 4) Exact preorder-preserving reduction across chunks
        for ichu in range(n_chunks):
            idx = cmi_p[ichu]
            if idx >= 0:
                length = cml_p[ichu]
                if length < min_len or (length == min_len and idx < min_i):
                    min_len = length
                    min_i = idx

    return min_i


def bal_step12_fused(
    Py_ssize_t n,
    Py_ssize_t k,
    const floating[:, ::1] dm,
    floating[:, ::1] ad2,
    floating[:, ::1] adk,
    floating[::1] lens,
    Py_ssize_t[:, ::1] tree,
    Py_ssize_t[::1] order,
    Py_ssize_t[::1] sizes,
    Py_ssize_t tree_par_th,
    Py_ssize_t num_threads,
    Py_ssize_t chunk_factor,
    Py_ssize_t[::1] clade_starts,
    Py_ssize_t[::1] clade_ends,
    Py_ssize_t[::1] clade_voff,
    Py_ssize_t[::1] chunk_bounds,
    Py_ssize_t[::1] trunk_idx,
    Py_ssize_t[::1] trunk_voff,
    Py_ssize_t[::1] chunk_min_i,
    floating[::1] chunk_min_len,
):
    """Fused Step 1 (`adk`) + Step 2 (`min_branch`) for a dense 2D `dm`."""
    cdef Py_ssize_t min_i
    with nogil:
        min_i = _bal_step12_fused_ptr(
            n, &dm[k, 0], &ad2[0, 0], &ad2[1, 0], &adk[0, 0], &adk[1, 0],
            &lens[0], &tree[0, 0], &order[0], &sizes[0],
            tree_par_th, num_threads, chunk_factor,
            &clade_starts[0], &clade_ends[0], &clade_voff[0], &chunk_bounds[0],
            &trunk_idx[0], &trunk_voff[0], &chunk_min_i[0], &chunk_min_len[0],
        )
    return min_i


def bal_step12_fused_row(
    Py_ssize_t n,
    const floating[::1] dm_k,
    floating[:, ::1] ad2,
    floating[:, ::1] adk,
    floating[::1] lens,
    Py_ssize_t[:, ::1] tree,
    Py_ssize_t[::1] order,
    Py_ssize_t[::1] sizes,
    Py_ssize_t tree_par_th,
    Py_ssize_t num_threads,
    Py_ssize_t chunk_factor,
    Py_ssize_t[::1] clade_starts,
    Py_ssize_t[::1] clade_ends,
    Py_ssize_t[::1] clade_voff,
    Py_ssize_t[::1] chunk_bounds,
    Py_ssize_t[::1] trunk_idx,
    Py_ssize_t[::1] trunk_voff,
    Py_ssize_t[::1] chunk_min_i,
    floating[::1] chunk_min_len,
):
    """Fused Step 1 (`adk`) + Step 2 (`min_branch`) for a 1D row prefix `dm_k`."""
    cdef Py_ssize_t min_i
    with nogil:
        min_i = _bal_step12_fused_ptr(
            n, &dm_k[0], &ad2[0, 0], &ad2[1, 0], &adk[0, 0], &adk[1, 0],
            &lens[0], &tree[0, 0], &order[0], &sizes[0],
            tree_par_th, num_threads, chunk_factor,
            &clade_starts[0], &clade_ends[0], &clade_voff[0], &chunk_bounds[0],
            &trunk_idx[0], &trunk_voff[0], &chunk_min_i[0], &chunk_min_len[0],
        )
    return min_i


# =============================================================================
# Shared Step 3 (`cdef inline`) helpers for dense & lazy paths
# =============================================================================

cdef inline void _bal_ad2_finish_root_ptr(
    Py_ssize_t n,
    const floating* dm_row,
    floating* ad2l,
    floating* ad2u,
    floating* adkl,
    floating* adku,
    Py_ssize_t* tree_p,
    Py_ssize_t* order_p,
    Py_ssize_t* sizes_p,
    Py_ssize_t* deeps_p,
    floating* npots_p,
    floating* d_node_p,
    Py_ssize_t* cs_p,
    Py_ssize_t* ce_p,
    Py_ssize_t* cv_p,
    Py_ssize_t* cb_p,
    Py_ssize_t* ti_p,
    Py_ssize_t* tv_p,
    Py_ssize_t tree_par_th,
    Py_ssize_t num_threads,
    Py_ssize_t chunk_factor,
) noexcept nogil:
    cdef Py_ssize_t lnk = n
    cdef Py_ssize_t kay = n + 1
    cdef Py_ssize_t i, j, t, u, base, left, d_rel
    cdef Py_ssize_t ichu, icla, enc, capacity, n_clades, n_chunks, n_trunk, space, cur_in_chunk
    cdef floating val

    sizes_p[kay] = 1
    ad2u[kay] = adku[0]
    ad2l[lnk] = ad2l[kay] = adkl[0]
    ad2u[lnk] = <floating>0.5 * (ad2u[tree_p[0]] + ad2u[tree_p[1]])

    if num_threads > 1 and n >= tree_par_th:
        enc = num_threads * chunk_factor
        capacity = (n + enc - 1) // enc
        if capacity < 128:
            capacity = 128
        cb_p[0] = 0
        n_clades = 0
        n_chunks = 1
        n_trunk = 0
        space = capacity
        cur_in_chunk = 0
        _append_interval_chunks(
            1, n, 0, capacity, order_p, sizes_p,
            cs_p, ce_p, cv_p, cb_p, ti_p, tv_p,
            &n_clades, &n_chunks, &n_trunk, &space, &cur_in_chunk,
        )
        if cur_in_chunk > 0:
            cb_p[n_chunks] = n_clades
        else:
            n_chunks -= 1

        for ichu in prange(n_chunks, schedule="dynamic", num_threads=num_threads):
            for icla in range(cb_p[ichu], cb_p[ichu + 1]):
                for j in range(ce_p[icla] - 1, cs_p[icla] - 1, -1):
                    u = order_p[j]
                    base = u << 2
                    left = tree_p[base]
                    if left == 0:
                        val = dm_row[tree_p[base + 1]]
                    else:
                        val = <floating>0.5 * (d_node_p[left] + d_node_p[tree_p[base + 1]])
                    d_node_p[u] = val
                    d_rel = deeps_p[u]
                    ad2u[u] += npots_p[d_rel] * (adkl[u] - val)
                    deeps_p[u] = d_rel + 1

        for t in range(n_trunk - 1, -1, -1):
            u = order_p[ti_p[t]]
            base = u << 2
            val = <floating>0.5 * (d_node_p[tree_p[base]] + d_node_p[tree_p[base + 1]])
            d_node_p[u] = val
            d_rel = deeps_p[u]
            ad2u[u] += npots_p[d_rel] * (adkl[u] - val)
            deeps_p[u] = d_rel + 1
    else:
        for i in range(n - 1, 0, -1):
            u = order_p[i]
            base = u << 2
            left = tree_p[base]
            if left == 0:
                val = dm_row[tree_p[base + 1]]
            else:
                val = <floating>0.5 * (d_node_p[left] + d_node_p[tree_p[base + 1]])
            d_node_p[u] = val
            d_rel = deeps_p[u]
            ad2u[u] += npots_p[d_rel] * (adkl[u] - val)
            deeps_p[u] = d_rel + 1

    sizes_p[0] = n + 2
    sizes_p[lnk] = n
    deeps_p[lnk] = 1
    deeps_p[kay] = 1


cdef inline void _bal_ad2_finish_reg_ptr(
    Py_ssize_t n,
    Py_ssize_t itag,
    Py_ssize_t tag,
    Py_ssize_t size,
    Py_ssize_t deep,
    Py_ssize_t m_low,
    bint use_up_par,
    bint use_low_par,
    Py_ssize_t n_chunks,
    Py_ssize_t n_trunk,
    const floating* d_up_leaf_ptr,
    const floating* d_low_leaf_ptr,
    floating* ad2l,
    floating* ad2u,
    floating* adkl,
    floating* adku,
    Py_ssize_t* tree_p,
    Py_ssize_t* order_p,
    Py_ssize_t* sizes_p,
    Py_ssize_t* deeps_p,
    floating* npots_p,
    Py_ssize_t* ancs_p,
    Py_ssize_t* cuz_starts_p,
    Py_ssize_t* cuz_ends_p,
    floating* d_node_p,
    floating* d_anc_u_p,
    Py_ssize_t* cs_p,
    Py_ssize_t* ce_p,
    Py_ssize_t* cv_p,
    Py_ssize_t* cb_p,
    Py_ssize_t* ti_p,
    Py_ssize_t* tv_p,
    Py_ssize_t num_threads,
    Py_ssize_t chunk_factor,
) noexcept nogil:
    cdef Py_ssize_t lnk = n
    cdef Py_ssize_t kay = n + 1
    cdef Py_ssize_t iaft = itag + size
    cdef Py_ssize_t par = tree_p[(tag << 2) + 2]
    cdef Py_ssize_t sib = tree_p[(tag << 2) + 3]
    cdef Py_ssize_t i, j, t, v, u, cur, base, left, d_rel, icuz, v_off
    cdef Py_ssize_t ichu, icla, enc, capacity, n_clades, space, cur_in_chunk
    cdef floating val, old_u, old_l, npot

    # Serial T_low bottom-up before T_up (when m_low > 1 and not parallelizing T_low)
    if m_low > 1 and not use_low_par:
        for i in range(iaft - 1, itag, -1):
            u = order_p[i]
            base = u << 2
            left = tree_p[base]
            if left == 0:
                val = d_low_leaf_ptr[tree_p[base + 1]]
            else:
                val = <floating>0.5 * (d_node_p[left] + d_node_p[tree_p[base + 1]])
            d_node_p[u] = val
            d_rel = deeps_p[u]
            ad2u[u] += npots_p[d_rel - deep] * (adkl[u] - val)
            deeps_p[u] = d_rel + 1

    # Fused bottom-up (`d_node` + `ad2u`) across ALL cousin clades of T_up
    if use_up_par and n_chunks > 0:
        for ichu in prange(n_chunks, schedule="dynamic", num_threads=num_threads):
            for icla in range(cb_p[ichu], cb_p[ichu + 1]):
                v_off = cv_p[icla]
                for j in range(ce_p[icla] - 1, cs_p[icla] - 1, -1):
                    u = order_p[j]
                    base = u << 2
                    left = tree_p[base]
                    if left == 0:
                        val = d_up_leaf_ptr[tree_p[base + 1]]
                    else:
                        val = <floating>0.5 * (d_node_p[left] + d_node_p[tree_p[base + 1]])
                    d_node_p[u] = val
                    ad2u[u] += npots_p[deeps_p[u] + v_off] * (adkl[u] - val)

        for t in range(n_trunk - 1, -1, -1):
            u = order_p[ti_p[t]]
            base = u << 2
            val = <floating>0.5 * (d_node_p[tree_p[base]] + d_node_p[tree_p[base + 1]])
            d_node_p[u] = val
            ad2u[u] += npots_p[deeps_p[u] + tv_p[t]] * (adkl[u] - val)

        for v in range(deep):
            u = order_p[cuz_starts_p[v]]
            base = u << 2
            left = tree_p[base]
            if left == 0:
                d_node_p[u] = d_up_leaf_ptr[tree_p[base + 1]]
            else:
                d_node_p[u] = <floating>0.5 * (d_node_p[left] + d_node_p[tree_p[base + 1]])
    else:
        for v in range(deep):
            icuz = cuz_starts_p[v]
            v_off = 2 * v + 1 - deep
            for i in range(cuz_ends_p[v] - 1, icuz, -1):
                u = order_p[i]
                base = u << 2
                left = tree_p[base]
                if left == 0:
                    val = d_up_leaf_ptr[tree_p[base + 1]]
                else:
                    val = <floating>0.5 * (d_node_p[left] + d_node_p[tree_p[base + 1]])
                d_node_p[u] = val
                ad2u[u] += npots_p[deeps_p[u] + v_off] * (adkl[u] - val)
            u = order_p[icuz]
            base = u << 2
            left = tree_p[base]
            if left == 0:
                d_node_p[u] = d_up_leaf_ptr[tree_p[base + 1]]
            else:
                d_node_p[u] = <floating>0.5 * (d_node_p[left] + d_node_p[tree_p[base + 1]])

    # Parallel T_low bottom-up (reuses chunk scratch arrays now that T_up is done)
    if m_low > 1 and use_low_par:
        enc = num_threads * chunk_factor
        capacity = (size + enc - 1) // enc
        if capacity < 128:
            capacity = 128
        cb_p[0] = 0
        n_clades = 0
        n_chunks = 1
        n_trunk = 0
        space = capacity
        cur_in_chunk = 0
        _append_interval_chunks(
            itag + 1, iaft, -deep, capacity, order_p, sizes_p,
            cs_p, ce_p, cv_p, cb_p, ti_p, tv_p,
            &n_clades, &n_chunks, &n_trunk, &space, &cur_in_chunk,
        )
        if cur_in_chunk > 0:
            cb_p[n_chunks] = n_clades
        else:
            n_chunks -= 1

        for ichu in prange(n_chunks, schedule="dynamic", num_threads=num_threads):
            for icla in range(cb_p[ichu], cb_p[ichu + 1]):
                for j in range(ce_p[icla] - 1, cs_p[icla] - 1, -1):
                    u = order_p[j]
                    base = u << 2
                    left = tree_p[base]
                    if left == 0:
                        val = d_low_leaf_ptr[tree_p[base + 1]]
                    else:
                        val = <floating>0.5 * (d_node_p[left] + d_node_p[tree_p[base + 1]])
                    d_node_p[u] = val
                    d_rel = deeps_p[u]
                    ad2u[u] += npots_p[d_rel - deep] * (adkl[u] - val)
                    deeps_p[u] = d_rel + 1

        for t in range(n_trunk - 1, -1, -1):
            u = order_p[ti_p[t]]
            base = u << 2
            val = <floating>0.5 * (d_node_p[tree_p[base]] + d_node_p[tree_p[base + 1]])
            d_node_p[u] = val
            d_rel = deeps_p[u]
            ad2u[u] += npots_p[d_rel - deep] * (adkl[u] - val)
            deeps_p[u] = d_rel + 1

    # Top-down spine `d_anc_u` + O(deep) spine `ad2` updates
    d_anc_u_p[deep - 1] = d_up_leaf_ptr[0]
    for v in range(deep - 2, -1, -1):
        d_anc_u_p[v] = <floating>0.5 * (
            d_anc_u_p[v + 1] + d_node_p[order_p[cuz_starts_p[v + 1]]]
        )

    old_u = ad2u[tag]
    old_l = ad2l[tag]

    ad2u[lnk] = <floating>0.5 * (old_u + adku[par])
    ad2l[lnk] = ad2l[sib] = <floating>0.5 * (old_l + adkl[sib])
    ad2u[tag] = <floating>0.5 * (old_u + old_l)
    ad2u[kay] = adku[tag]
    ad2l[tag] = ad2l[kay] = adkl[tag]

    for v in range(1, deep):
        u = order_p[cuz_starts_p[v]]
        cur = ancs_p[v - 1]
        npot = npots_p[v + 1]
        ad2l[u] = ad2l[cur] = ad2l[u] + npot * (adkl[u] - d_node_p[u])
        ad2u[cur] += npot * (adku[ancs_p[v]] - d_anc_u_p[v])

    sizes_p[kay] = 1
    sizes_p[lnk] = size + 2
    deeps_p[lnk] = deep
    deeps_p[tag] = deep + 1
    deeps_p[kay] = deep + 1
    for v in range(deep):
        sizes_p[ancs_p[v]] += 2


# =============================================================================
# Step 3 Dense Fast Path (zero-copy 2D `dm`, 100% v0.2 speed)
# =============================================================================

def bal_ad2_insert_dfree(
    Py_ssize_t n,
    Py_ssize_t k,
    Py_ssize_t itag,
    const floating[:, ::1] dm,
    floating[:, ::1] ad2,
    floating[:, ::1] adk,
    Py_ssize_t[:, ::1] tree,
    Py_ssize_t[::1] order,
    Py_ssize_t[::1] sizes,
    Py_ssize_t[::1] deeps,
    floating[::1] npots,
    Py_ssize_t[::1] ancs,
    Py_ssize_t[::1] cuz_starts,
    Py_ssize_t[::1] cuz_ends,
    Py_ssize_t[::1] tax_a,
    floating[::1] w_a,
    floating[::1] w_b_tax,
    floating[::1] d_to_a_tax,
    floating[::1] d_a_to_b,
    floating[::1] d_node,
    floating[::1] d_anc_u,
    Py_ssize_t[::1] clade_starts,
    Py_ssize_t[::1] clade_ends,
    Py_ssize_t[::1] clade_voff,
    Py_ssize_t[::1] chunk_bounds,
    Py_ssize_t[::1] trunk_idx,
    Py_ssize_t[::1] trunk_voff,
    floating[::1] partial_dots,
    Py_ssize_t tree_par_th,
    Py_ssize_t matvec_par_th,
    Py_ssize_t num_threads,
    Py_ssize_t chunk_factor,
    Py_ssize_t max_depth = 0,
):
    """Step 3 (dense fast path): Exact Delta-Free update of `ad2` before `insert_taxon`."""
    cdef Py_ssize_t tag = order[itag]
    cdef Py_ssize_t size = sizes[tag]
    cdef Py_ssize_t deep = deeps[tag]
    cdef Py_ssize_t iaft = itag + size
    cdef Py_ssize_t m_low = (size + 1) >> 1
    cdef Py_ssize_t m_up = k - m_low
    cdef Py_ssize_t s_k = m_low if m_low <= m_up else m_up

    cdef Py_ssize_t i, j, t, v, u, anc, cur, icur, ianc, icuz, s_cur, s_cuz
    cdef Py_ssize_t d_rel, n_a, tax_id, tid, chunk_sz, t0, t1, a_idx, a0, a1, a_lim
    cdef Py_ssize_t icla, ichu, v_off, capacity, enc, n_clades, n_chunks, n_trunk, space, cur_in_chunk
    cdef Py_ssize_t n_up_nodes = n - size
    cdef bint use_up_par, use_low_par
    cdef floating w0, w1, w2, w3, v0, v1, v2, v3
    cdef floating dot_a, d0, d1, d2, d3, wb
    cdef const floating* r0
    cdef const floating* r1
    cdef const floating* r2
    cdef const floating* r3
    cdef const floating* d_up_leaf_ptr = NULL
    cdef const floating* d_low_leaf_ptr = NULL

    cdef floating* ad2l = &ad2[0, 0]
    cdef floating* ad2u = &ad2[1, 0]
    cdef floating* adkl = &adk[0, 0]
    cdef floating* adku = &adk[1, 0]
    cdef floating* npots_p = &npots[0]
    cdef floating* d_node_p = &d_node[0]
    cdef floating* d_anc_u_p = &d_anc_u[0]
    cdef floating* d_to_a_p = &d_to_a_tax[0]
    cdef floating* w_b_p = &w_b_tax[0]
    cdef floating* w_a_p = &w_a[0]
    cdef floating* d_ab_p = &d_a_to_b[0]
    cdef floating* pdots_p = &partial_dots[0]
    cdef Py_ssize_t* ancs_p = &ancs[0]
    cdef Py_ssize_t* cuz_starts_p = &cuz_starts[0]
    cdef Py_ssize_t* cuz_ends_p = &cuz_ends[0]
    cdef Py_ssize_t* tax_a_p = &tax_a[0]
    cdef Py_ssize_t* tree_p = &tree[0, 0]
    cdef Py_ssize_t* order_p = &order[0]
    cdef Py_ssize_t* sizes_p = &sizes[0]
    cdef Py_ssize_t* deeps_p = &deeps[0]
    cdef Py_ssize_t* cs_p = &clade_starts[0]
    cdef Py_ssize_t* ce_p = &clade_ends[0]
    cdef Py_ssize_t* cv_p = &clade_voff[0]
    cdef Py_ssize_t* cb_p = &chunk_bounds[0]
    cdef Py_ssize_t* ti_p = &trunk_idx[0]
    cdef Py_ssize_t* tv_p = &trunk_voff[0]

    with nogil:
        if itag == 0:
            _bal_ad2_finish_root_ptr(
                n, &dm[0, 0], ad2l, ad2u, adkl, adku, tree_p, order_p, sizes_p,
                deeps_p, npots_p, d_node_p, cs_p, ce_p, cv_p, cb_p, ti_p, tv_p,
                tree_par_th, num_threads, chunk_factor,
            )
            s_k = 1
        else:
            icur = itag
            s_cur = size
            v = 0
            while icur:
                cur = order_p[icur]
                anc = tree[cur, 2]
                ancs_p[v] = anc
                if tree[anc, 0] == cur:
                    ianc = icur - 1
                    icuz = icur + s_cur
                    s_cuz = sizes_p[order_p[icuz]]
                else:
                    s_cuz = sizes_p[tree[anc, 0]]
                    ianc = icur - s_cuz - 1
                    icuz = ianc + 1
                cuz_starts_p[v] = icuz
                cuz_ends_p[v] = icuz + s_cuz
                icur = ianc
                s_cur = sizes_p[anc]
                v += 1

            use_up_par = (num_threads > 1) and (n_up_nodes >= tree_par_th)
            use_low_par = (num_threads > 1) and (size >= tree_par_th)

            n_clades = 0
            n_chunks = 0
            n_trunk = 0
            if use_up_par:
                enc = num_threads * chunk_factor
                capacity = (n_up_nodes + enc - 1) // enc
                if capacity < 128:
                    capacity = 128
                cb_p[0] = 0
                n_chunks = 1
                space = capacity
                cur_in_chunk = 0
                for v in range(deep):
                    if cuz_starts_p[v] + 1 < cuz_ends_p[v]:
                        _append_interval_chunks(
                            cuz_starts_p[v] + 1, cuz_ends_p[v], 2 * v + 1 - deep,
                            capacity, order_p, sizes_p,
                            cs_p, ce_p, cv_p, cb_p, ti_p, tv_p,
                            &n_clades, &n_chunks, &n_trunk, &space, &cur_in_chunk,
                        )
                if cur_in_chunk > 0:
                    cb_p[n_chunks] = n_clades
                else:
                    n_chunks -= 1

            if m_low == 1:
                tax_id = tree[tag, 1]
                d_up_leaf_ptr = &dm[tax_id, 0]
            else:
                if max_depth > 0:
                    memset(w_b_p, 0, <size_t>(k * sizeof(floating)))

                if m_low <= m_up:
                    n_a = 0
                    for i in range(itag, iaft):
                        u = order_p[i]
                        if tree[u, 0] == 0:
                            d_rel = deeps_p[u] - deep
                            if max_depth == 0 or d_rel <= max_depth:
                                tax_id = tree[u, 1]
                                tax_a_p[n_a] = tax_id
                                w_a_p[n_a] = npots_p[d_rel]
                                if max_depth == 0:
                                    w_b_p[tax_id] = <floating>0.0
                                n_a += 1

                    w_b_p[0] = npots_p[deep]
                    if use_up_par and n_chunks > 0:
                        for ichu in prange(n_chunks, schedule="dynamic", num_threads=num_threads):
                            for icla in range(cb_p[ichu], cb_p[ichu + 1]):
                                v_off = cv_p[icla]
                                for j in range(cs_p[icla], ce_p[icla]):
                                    u = order_p[j]
                                    if tree[u, 0] == 0:
                                        w_b_p[tree[u, 1]] = npots_p[deeps_p[u] + v_off]
                        for v in range(deep):
                            u = order_p[cuz_starts_p[v]]
                            if tree[u, 0] == 0:
                                w_b_p[tree[u, 1]] = npots_p[v + 1]
                    else:
                        for v in range(deep):
                            v_off = 2 * v + 1 - deep
                            for i in range(cuz_starts_p[v], cuz_ends_p[v]):
                                u = order_p[i]
                                if tree[u, 0] == 0:
                                    w_b_p[tree[u, 1]] = npots_p[deeps_p[u] + v_off]
                else:
                    n_a = 0
                    if max_depth == 0 or deep <= max_depth:
                        tax_a_p[n_a] = 0
                        w_a_p[n_a] = npots_p[deep]
                        if max_depth == 0:
                            w_b_p[0] = <floating>0.0
                        n_a += 1
                    for v in range(deep):
                        v_off = 2 * v + 1 - deep
                        for i in range(cuz_starts_p[v], cuz_ends_p[v]):
                            u = order_p[i]
                            if tree[u, 0] == 0:
                                d_rel = deeps_p[u] + v_off
                                if max_depth == 0 or d_rel <= max_depth:
                                    tax_id = tree[u, 1]
                                    tax_a_p[n_a] = tax_id
                                    w_a_p[n_a] = npots_p[d_rel]
                                    if max_depth == 0:
                                        w_b_p[tax_id] = <floating>0.0
                                    n_a += 1

                    for i in range(itag + 1, iaft):
                        u = order_p[i]
                        if tree[u, 0] == 0:
                            w_b_p[tree[u, 1]] = npots_p[deeps_p[u] - deep]

                if n_a == 0:
                    memset(d_to_a_p, 0, <size_t>(k * sizeof(floating)))
                elif num_threads > 1 and n_a * k >= matvec_par_th and k >= num_threads * 4:
                    chunk_sz = (k + num_threads - 1) // num_threads
                    a0 = 0
                    while a0 < n_a:
                        a1 = a0 + 64
                        if a1 > n_a:
                            a1 = n_a

                        for tid in prange(num_threads, schedule="static", num_threads=num_threads):
                            t0 = tid * chunk_sz
                            t1 = t0 + chunk_sz
                            if t1 > k:
                                t1 = k
                            if t0 < t1:
                                a_idx = a0
                                if a0 == 0:
                                    r0 = &dm[tax_a_p[0], 0]
                                    w0 = w_a_p[0]
                                    d0 = <floating>0.0
                                    for t in range(t0, t1):
                                        v0 = r0[t]
                                        d_to_a_p[t] = w0 * v0
                                        d0 = d0 + w_b_p[t] * v0
                                    pdots_p[tid * 64] = d0
                                    a_idx = 1

                                a_lim = a1 - 3
                                while a_idx < a_lim:
                                    r0 = &dm[tax_a_p[a_idx], 0]
                                    r1 = &dm[tax_a_p[a_idx + 1], 0]
                                    r2 = &dm[tax_a_p[a_idx + 2], 0]
                                    r3 = &dm[tax_a_p[a_idx + 3], 0]
                                    w0 = w_a_p[a_idx]
                                    w1 = w_a_p[a_idx + 1]
                                    w2 = w_a_p[a_idx + 2]
                                    w3 = w_a_p[a_idx + 3]
                                    d0 = <floating>0.0
                                    d1 = <floating>0.0
                                    d2 = <floating>0.0
                                    d3 = <floating>0.0
                                    for t in range(t0, t1):
                                        wb = w_b_p[t]
                                        v0 = r0[t]
                                        v1 = r1[t]
                                        v2 = r2[t]
                                        v3 = r3[t]
                                        d_to_a_p[t] += w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3
                                        d0 = d0 + wb * v0
                                        d1 = d1 + wb * v1
                                        d2 = d2 + wb * v2
                                        d3 = d3 + wb * v3
                                    pdots_p[tid * 64 + (a_idx - a0)] = d0
                                    pdots_p[tid * 64 + (a_idx + 1 - a0)] = d1
                                    pdots_p[tid * 64 + (a_idx + 2 - a0)] = d2
                                    pdots_p[tid * 64 + (a_idx + 3 - a0)] = d3
                                    a_idx = a_idx + 4

                                while a_idx < a1:
                                    r0 = &dm[tax_a_p[a_idx], 0]
                                    w0 = w_a_p[a_idx]
                                    d0 = <floating>0.0
                                    for t in range(t0, t1):
                                        v0 = r0[t]
                                        d_to_a_p[t] += w0 * v0
                                        d0 = d0 + w_b_p[t] * v0
                                    pdots_p[tid * 64 + (a_idx - a0)] = d0
                                    a_idx = a_idx + 1
                            else:
                                for a_idx in range(a0, a1):
                                    pdots_p[tid * 64 + (a_idx - a0)] = <floating>0.0

                        for a_idx in range(a0, a1):
                            dot_a = <floating>0.0
                            for tid in range(num_threads):
                                dot_a += pdots_p[tid * 64 + (a_idx - a0)]
                            d_ab_p[a_idx] = dot_a
                        a0 = a1
                else:
                    r0 = &dm[tax_a_p[0], 0]
                    w0 = w_a_p[0]
                    d0 = <floating>0.0
                    for t in range(k):
                        v0 = r0[t]
                        d_to_a_p[t] = w0 * v0
                        d0 += w_b_p[t] * v0
                    d_ab_p[0] = d0

                    a_idx = 1
                    a_lim = n_a - 3
                    while a_idx < a_lim:
                        r0 = &dm[tax_a_p[a_idx], 0]
                        r1 = &dm[tax_a_p[a_idx + 1], 0]
                        r2 = &dm[tax_a_p[a_idx + 2], 0]
                        r3 = &dm[tax_a_p[a_idx + 3], 0]
                        w0 = w_a_p[a_idx]
                        w1 = w_a_p[a_idx + 1]
                        w2 = w_a_p[a_idx + 2]
                        w3 = w_a_p[a_idx + 3]
                        d0 = <floating>0.0
                        d1 = <floating>0.0
                        d2 = <floating>0.0
                        d3 = <floating>0.0
                        for t in range(k):
                            wb = w_b_p[t]
                            v0 = r0[t]
                            v1 = r1[t]
                            v2 = r2[t]
                            v3 = r3[t]
                            d_to_a_p[t] += w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3
                            d0 += wb * v0
                            d1 += wb * v1
                            d2 += wb * v2
                            d3 += wb * v3
                        d_ab_p[a_idx] = d0
                        d_ab_p[a_idx + 1] = d1
                        d_ab_p[a_idx + 2] = d2
                        d_ab_p[a_idx + 3] = d3
                        a_idx += 4

                    while a_idx < n_a:
                        r0 = &dm[tax_a_p[a_idx], 0]
                        w0 = w_a_p[a_idx]
                        d0 = <floating>0.0
                        for t in range(k):
                            v0 = r0[t]
                            d_to_a_p[t] += w0 * v0
                            d0 += w_b_p[t] * v0
                        d_ab_p[a_idx] = d0
                        a_idx += 1

                for a_idx in range(n_a):
                    w_b_p[tax_a_p[a_idx]] = d_ab_p[a_idx]

                if m_low <= m_up:
                    d_up_leaf_ptr = d_to_a_p
                    d_low_leaf_ptr = w_b_p
                else:
                    d_up_leaf_ptr = w_b_p
                    d_low_leaf_ptr = d_to_a_p

            _bal_ad2_finish_reg_ptr(
                n, itag, tag, size, deep, m_low, use_up_par, use_low_par,
                n_chunks, n_trunk, d_up_leaf_ptr, d_low_leaf_ptr,
                ad2l, ad2u, adkl, adku, tree_p, order_p, sizes_p, deeps_p,
                npots_p, ancs_p, cuz_starts_p, cuz_ends_p, d_node_p, d_anc_u_p,
                cs_p, ce_p, cv_p, cb_p, ti_p, tv_p, num_threads, chunk_factor,
            )

    return s_k


# =============================================================================
# Step 3 Split Kernels for `LazyDistanceMatrix` (plain NumPy buffers, zero C structs)
# =============================================================================

def bal_ad2_step3_prep(
    Py_ssize_t n,
    Py_ssize_t k,
    Py_ssize_t itag,
    Py_ssize_t[:, ::1] tree,
    Py_ssize_t[::1] order,
    Py_ssize_t[::1] sizes,
    Py_ssize_t[::1] deeps,
    floating[::1] npots,
    Py_ssize_t[::1] ancs,
    Py_ssize_t[::1] cuz_starts,
    Py_ssize_t[::1] cuz_ends,
    Py_ssize_t[::1] tax_a,
    floating[::1] w_a,
    floating[::1] w_b_tax,
    Py_ssize_t[::1] clade_starts,
    Py_ssize_t[::1] clade_ends,
    Py_ssize_t[::1] clade_voff,
    Py_ssize_t[::1] chunk_bounds,
    Py_ssize_t[::1] trunk_idx,
    Py_ssize_t[::1] trunk_voff,
    Py_ssize_t tree_par_th,
    Py_ssize_t num_threads,
    Py_ssize_t chunk_factor,
    Py_ssize_t max_depth = 0,
):
    """Prepare Step 3 for lazy distance fetching.

    Returns `(mode, aux, s_k, n_chunks, n_trunk)`:
    - `mode == 0`: root insertion (`itag == 0`), fetch `dm.row_prefix(0, k)`.
    - `mode == 1`: external edge (`m_low == 1`), `aux = tax_id`, fetch `dm.row_prefix(aux, k)`.
    - `mode == 2`: internal edge (`m_low > 1`), `aux = n_a`, fetch tiled `dm.row_block(tax_a[a0:a1], k)`.
    """
    if itag == 0:
        return 0, 0, 1, 0, 0

    cdef Py_ssize_t tag = order[itag]
    cdef Py_ssize_t size = sizes[tag]
    cdef Py_ssize_t deep = deeps[tag]
    cdef Py_ssize_t iaft = itag + size
    cdef Py_ssize_t m_low = (size + 1) >> 1
    cdef Py_ssize_t m_up = k - m_low
    cdef Py_ssize_t s_k = m_low if m_low <= m_up else m_up
    cdef Py_ssize_t n_up_nodes = n - size
    cdef bint use_up_par = (num_threads > 1) and (n_up_nodes >= tree_par_th)

    cdef Py_ssize_t i, j, v, u, anc, cur, icur, ianc, icuz, s_cur, s_cuz
    cdef Py_ssize_t d_rel, n_a = 0, tax_id = 0, icla, ichu, v_off
    cdef Py_ssize_t capacity, enc, n_clades = 0, n_chunks = 0, n_trunk = 0, space, cur_in_chunk

    cdef Py_ssize_t* order_p = &order[0]
    cdef Py_ssize_t* sizes_p = &sizes[0]
    cdef Py_ssize_t* deeps_p = &deeps[0]
    cdef Py_ssize_t* ancs_p = &ancs[0]
    cdef Py_ssize_t* cuz_starts_p = &cuz_starts[0]
    cdef Py_ssize_t* cuz_ends_p = &cuz_ends[0]
    cdef Py_ssize_t* tax_a_p = &tax_a[0]
    cdef floating* npots_p = &npots[0]
    cdef floating* w_a_p = &w_a[0]
    cdef floating* w_b_p = &w_b_tax[0]
    cdef Py_ssize_t* cs_p = &clade_starts[0]
    cdef Py_ssize_t* ce_p = &clade_ends[0]
    cdef Py_ssize_t* cv_p = &clade_voff[0]
    cdef Py_ssize_t* cb_p = &chunk_bounds[0]
    cdef Py_ssize_t* ti_p = &trunk_idx[0]
    cdef Py_ssize_t* tv_p = &trunk_voff[0]

    with nogil:
        icur = itag
        s_cur = size
        v = 0
        while icur:
            cur = order_p[icur]
            anc = tree[cur, 2]
            ancs_p[v] = anc
            if tree[anc, 0] == cur:
                ianc = icur - 1
                icuz = icur + s_cur
                s_cuz = sizes_p[order_p[icuz]]
            else:
                s_cuz = sizes_p[tree[anc, 0]]
                ianc = icur - s_cuz - 1
                icuz = ianc + 1
            cuz_starts_p[v] = icuz
            cuz_ends_p[v] = icuz + s_cuz
            icur = ianc
            s_cur = sizes_p[anc]
            v += 1

        if use_up_par:
            enc = num_threads * chunk_factor
            capacity = (n_up_nodes + enc - 1) // enc
            if capacity < 128:
                capacity = 128
            cb_p[0] = 0
            n_chunks = 1
            space = capacity
            cur_in_chunk = 0
            for v in range(deep):
                if cuz_starts_p[v] + 1 < cuz_ends_p[v]:
                    _append_interval_chunks(
                        cuz_starts_p[v] + 1, cuz_ends_p[v], 2 * v + 1 - deep,
                        capacity, order_p, sizes_p,
                        cs_p, ce_p, cv_p, cb_p, ti_p, tv_p,
                        &n_clades, &n_chunks, &n_trunk, &space, &cur_in_chunk,
                    )
            if cur_in_chunk > 0:
                cb_p[n_chunks] = n_clades
            else:
                n_chunks -= 1

        if m_low == 1:
            tax_id = tree[tag, 1]
        else:
            if max_depth > 0:
                memset(w_b_p, 0, <size_t>(k * sizeof(floating)))

            if m_low <= m_up:
                n_a = 0
                for i in range(itag, iaft):
                    u = order_p[i]
                    if tree[u, 0] == 0:
                        d_rel = deeps_p[u] - deep
                        if max_depth == 0 or d_rel <= max_depth:
                            tax_id = tree[u, 1]
                            tax_a_p[n_a] = tax_id
                            w_a_p[n_a] = npots_p[d_rel]
                            if max_depth == 0:
                                w_b_p[tax_id] = <floating>0.0
                            n_a += 1

                w_b_p[0] = npots_p[deep]
                if use_up_par and n_chunks > 0:
                    for ichu in prange(n_chunks, schedule="dynamic", num_threads=num_threads):
                        for icla in range(cb_p[ichu], cb_p[ichu + 1]):
                            v_off = cv_p[icla]
                            for j in range(cs_p[icla], ce_p[icla]):
                                u = order_p[j]
                                if tree[u, 0] == 0:
                                    w_b_p[tree[u, 1]] = npots_p[deeps_p[u] + v_off]
                    for v in range(deep):
                        u = order_p[cuz_starts_p[v]]
                        if tree[u, 0] == 0:
                            w_b_p[tree[u, 1]] = npots_p[v + 1]
                else:
                    for v in range(deep):
                        v_off = 2 * v + 1 - deep
                        for i in range(cuz_starts_p[v], cuz_ends_p[v]):
                            u = order_p[i]
                            if tree[u, 0] == 0:
                                w_b_p[tree[u, 1]] = npots_p[deeps_p[u] + v_off]
            else:
                n_a = 0
                if max_depth == 0 or deep <= max_depth:
                    tax_a_p[n_a] = 0
                    w_a_p[n_a] = npots_p[deep]
                    if max_depth == 0:
                        w_b_p[0] = <floating>0.0
                    n_a += 1
                for v in range(deep):
                    v_off = 2 * v + 1 - deep
                    for i in range(cuz_starts_p[v], cuz_ends_p[v]):
                        u = order_p[i]
                        if tree[u, 0] == 0:
                            d_rel = deeps_p[u] + v_off
                            if max_depth == 0 or d_rel <= max_depth:
                                tax_id = tree[u, 1]
                                tax_a_p[n_a] = tax_id
                                w_a_p[n_a] = npots_p[d_rel]
                                if max_depth == 0:
                                    w_b_p[tax_id] = <floating>0.0
                                n_a += 1

                for i in range(itag + 1, iaft):
                    u = order_p[i]
                    if tree[u, 0] == 0:
                        w_b_p[tree[u, 1]] = npots_p[deeps_p[u] - deep]

    if m_low == 1:
        return 1, tax_id, s_k, n_chunks, n_trunk
    return 2, n_a, s_k, n_chunks, n_trunk


def bal_ad2_matvec_tile(
    const floating[:, ::1] tile,
    Py_ssize_t n_tile,
    Py_ssize_t k,
    bint is_first_tile,
    floating[::1] w_a_slice,
    floating[::1] w_b_tax,
    floating[::1] d_to_a_tax,
    floating[::1] d_ab_slice,
    floating[::1] partial_dots,
    Py_ssize_t matvec_par_th,
    Py_ssize_t num_threads,
):
    """4-way register-blocked matvec over a contiguous `(n_tile, k)` distance tile."""
    if n_tile <= 0 or k <= 0:
        return
    cdef Py_ssize_t tile_stride = tile.shape[1]
    cdef const floating* tile_0 = &tile[0, 0]
    cdef const floating* r0
    cdef const floating* r1
    cdef const floating* r2
    cdef const floating* r3
    cdef floating* w_a_p = &w_a_slice[0]
    cdef floating* w_b_p = &w_b_tax[0]
    cdef floating* d_to_a_p = &d_to_a_tax[0]
    cdef floating* d_ab_p = &d_ab_slice[0]
    cdef floating* pdots_p = &partial_dots[0]
    cdef Py_ssize_t tid, chunk_sz, t0, t1, t, a_idx, a0, a1, a_lim
    cdef floating w0, w1, w2, w3, v0, v1, v2, v3, wb, d0, d1, d2, d3, dot_a

    with nogil:
        if num_threads > 1 and n_tile * k >= matvec_par_th and k >= num_threads * 4:
            chunk_sz = (k + num_threads - 1) // num_threads
            a0 = 0
            while a0 < n_tile:
                a1 = a0 + 64
                if a1 > n_tile:
                    a1 = n_tile

                for tid in prange(num_threads, schedule="static", num_threads=num_threads):
                    t0 = tid * chunk_sz
                    t1 = t0 + chunk_sz
                    if t1 > k:
                        t1 = k
                    if t0 < t1:
                        a_idx = a0
                        if is_first_tile and a0 == 0:
                            r0 = tile_0
                            w0 = w_a_p[0]
                            d0 = <floating>0.0
                            for t in range(t0, t1):
                                v0 = r0[t]
                                d_to_a_p[t] = w0 * v0
                                d0 = d0 + w_b_p[t] * v0
                            pdots_p[tid * 64] = d0
                            a_idx = 1

                        a_lim = a1 - 3
                        while a_idx < a_lim:
                            r0 = tile_0 + a_idx * tile_stride
                            r1 = r0 + tile_stride
                            r2 = r1 + tile_stride
                            r3 = r2 + tile_stride
                            w0 = w_a_p[a_idx]
                            w1 = w_a_p[a_idx + 1]
                            w2 = w_a_p[a_idx + 2]
                            w3 = w_a_p[a_idx + 3]
                            d0 = <floating>0.0
                            d1 = <floating>0.0
                            d2 = <floating>0.0
                            d3 = <floating>0.0
                            for t in range(t0, t1):
                                wb = w_b_p[t]
                                v0 = r0[t]
                                v1 = r1[t]
                                v2 = r2[t]
                                v3 = r3[t]
                                d_to_a_p[t] += w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3
                                d0 = d0 + wb * v0
                                d1 = d1 + wb * v1
                                d2 = d2 + wb * v2
                                d3 = d3 + wb * v3
                            pdots_p[tid * 64 + (a_idx - a0)] = d0
                            pdots_p[tid * 64 + (a_idx + 1 - a0)] = d1
                            pdots_p[tid * 64 + (a_idx + 2 - a0)] = d2
                            pdots_p[tid * 64 + (a_idx + 3 - a0)] = d3
                            a_idx = a_idx + 4

                        while a_idx < a1:
                            r0 = tile_0 + a_idx * tile_stride
                            w0 = w_a_p[a_idx]
                            d0 = <floating>0.0
                            for t in range(t0, t1):
                                v0 = r0[t]
                                d_to_a_p[t] += w0 * v0
                                d0 = d0 + w_b_p[t] * v0
                            pdots_p[tid * 64 + (a_idx - a0)] = d0
                            a_idx = a_idx + 1
                    else:
                        for a_idx in range(a0, a1):
                            pdots_p[tid * 64 + (a_idx - a0)] = <floating>0.0

                for a_idx in range(a0, a1):
                    dot_a = <floating>0.0
                    for tid in range(num_threads):
                        dot_a += pdots_p[tid * 64 + (a_idx - a0)]
                    d_ab_p[a_idx] = dot_a
                a0 = a1
        else:
            a_idx = 0
            if is_first_tile:
                r0 = tile_0
                w0 = w_a_p[0]
                d0 = <floating>0.0
                for t in range(k):
                    v0 = r0[t]
                    d_to_a_p[t] = w0 * v0
                    d0 += w_b_p[t] * v0
                d_ab_p[0] = d0
                a_idx = 1

            a_lim = n_tile - 3
            while a_idx < a_lim:
                r0 = tile_0 + a_idx * tile_stride
                r1 = r0 + tile_stride
                r2 = r1 + tile_stride
                r3 = r2 + tile_stride
                w0 = w_a_p[a_idx]
                w1 = w_a_p[a_idx + 1]
                w2 = w_a_p[a_idx + 2]
                w3 = w_a_p[a_idx + 3]
                d0 = <floating>0.0
                d1 = <floating>0.0
                d2 = <floating>0.0
                d3 = <floating>0.0
                for t in range(k):
                    wb = w_b_p[t]
                    v0 = r0[t]
                    v1 = r1[t]
                    v2 = r2[t]
                    v3 = r3[t]
                    d_to_a_p[t] += w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3
                    d0 += wb * v0
                    d1 += wb * v1
                    d2 += wb * v2
                    d3 += wb * v3
                d_ab_p[a_idx] = d0
                d_ab_p[a_idx + 1] = d1
                d_ab_p[a_idx + 2] = d2
                d_ab_p[a_idx + 3] = d3
                a_idx += 4

            while a_idx < n_tile:
                r0 = tile_0 + a_idx * tile_stride
                w0 = w_a_p[a_idx]
                d0 = <floating>0.0
                for t in range(k):
                    v0 = r0[t]
                    d_to_a_p[t] += w0 * v0
                    d0 += w_b_p[t] * v0
                d_ab_p[a_idx] = d0
                a_idx += 1


def bal_ad2_step3_finish_root(
    Py_ssize_t n,
    const floating[::1] dm_row,
    floating[:, ::1] ad2,
    floating[:, ::1] adk,
    Py_ssize_t[:, ::1] tree,
    Py_ssize_t[::1] order,
    Py_ssize_t[::1] sizes,
    Py_ssize_t[::1] deeps,
    floating[::1] npots,
    floating[::1] d_node,
    Py_ssize_t[::1] clade_starts,
    Py_ssize_t[::1] clade_ends,
    Py_ssize_t[::1] clade_voff,
    Py_ssize_t[::1] chunk_bounds,
    Py_ssize_t[::1] trunk_idx,
    Py_ssize_t[::1] trunk_voff,
    Py_ssize_t tree_par_th,
    Py_ssize_t num_threads,
    Py_ssize_t chunk_factor,
):
    """Finish Step 3 for root insertion (`itag == 0`) using a 1D row prefix `dm_row`."""
    with nogil:
        _bal_ad2_finish_root_ptr(
            n, &dm_row[0], &ad2[0, 0], &ad2[1, 0], &adk[0, 0], &adk[1, 0],
            &tree[0, 0], &order[0], &sizes[0], &deeps[0], &npots[0], &d_node[0],
            &clade_starts[0], &clade_ends[0], &clade_voff[0], &chunk_bounds[0],
            &trunk_idx[0], &trunk_voff[0], tree_par_th, num_threads, chunk_factor,
        )


def bal_ad2_step3_finish_reg(
    Py_ssize_t n,
    Py_ssize_t k,
    Py_ssize_t itag,
    Py_ssize_t mode,
    Py_ssize_t n_a,
    Py_ssize_t n_chunks,
    Py_ssize_t n_trunk,
    const floating[::1] dm_row,
    floating[:, ::1] ad2,
    floating[:, ::1] adk,
    Py_ssize_t[:, ::1] tree,
    Py_ssize_t[::1] order,
    Py_ssize_t[::1] sizes,
    Py_ssize_t[::1] deeps,
    floating[::1] npots,
    Py_ssize_t[::1] ancs,
    Py_ssize_t[::1] cuz_starts,
    Py_ssize_t[::1] cuz_ends,
    Py_ssize_t[::1] tax_a,
    floating[::1] w_b_tax,
    floating[::1] d_to_a_tax,
    floating[::1] d_a_to_b,
    floating[::1] d_node,
    floating[::1] d_anc_u,
    Py_ssize_t[::1] clade_starts,
    Py_ssize_t[::1] clade_ends,
    Py_ssize_t[::1] clade_voff,
    Py_ssize_t[::1] chunk_bounds,
    Py_ssize_t[::1] trunk_idx,
    Py_ssize_t[::1] trunk_voff,
    Py_ssize_t tree_par_th,
    Py_ssize_t num_threads,
    Py_ssize_t chunk_factor,
):
    """Finish Step 3 for regular insertion (`mode == 1` ext or `mode == 2` int)."""
    cdef Py_ssize_t tag = order[itag]
    cdef Py_ssize_t size = sizes[tag]
    cdef Py_ssize_t deep = deeps[tag]
    cdef Py_ssize_t m_low = (size + 1) >> 1
    cdef Py_ssize_t m_up = k - m_low
    cdef bint use_up_par = (num_threads > 1) and ((n - size) >= tree_par_th)
    cdef bint use_low_par = (num_threads > 1) and (size >= tree_par_th)
    cdef Py_ssize_t a_idx
    cdef const floating* d_up_leaf_ptr
    cdef const floating* d_low_leaf_ptr = NULL
    cdef floating* w_b_p = &w_b_tax[0]
    cdef floating* d_to_a_p = &d_to_a_tax[0]
    cdef floating* d_ab_p = &d_a_to_b[0]
    cdef Py_ssize_t* tax_a_p = &tax_a[0]

    with nogil:
        if mode == 1:
            d_up_leaf_ptr = &dm_row[0]
        else:
            if n_a == 0:
                memset(d_to_a_p, 0, <size_t>(k * sizeof(floating)))
            for a_idx in range(n_a):
                w_b_p[tax_a_p[a_idx]] = d_ab_p[a_idx]
            if m_low <= m_up:
                d_up_leaf_ptr = d_to_a_p
                d_low_leaf_ptr = w_b_p
            else:
                d_up_leaf_ptr = w_b_p
                d_low_leaf_ptr = d_to_a_p

        _bal_ad2_finish_reg_ptr(
            n, itag, tag, size, deep, m_low, use_up_par, use_low_par,
            n_chunks, n_trunk, d_up_leaf_ptr, d_low_leaf_ptr,
            &ad2[0, 0], &ad2[1, 0], &adk[0, 0], &adk[1, 0],
            &tree[0, 0], &order[0], &sizes[0], &deeps[0], &npots[0],
            &ancs[0], &cuz_starts[0], &cuz_ends[0], &d_node[0], &d_anc_u[0],
            &clade_starts[0], &clade_ends[0], &clade_voff[0], &chunk_bounds[0],
            &trunk_idx[0], &trunk_voff[0], num_threads, chunk_factor,
        )


def insert_taxon(
    Py_ssize_t taxon,
    Py_ssize_t itag,
    Py_ssize_t size,
    Py_ssize_t[:, ::1] tree,
    Py_ssize_t[::1] preodr,
):
    """Step 4: Insert link and taxon nodes into `tree` and `preodr` (exact scikit-bio layout)."""
    cdef Py_ssize_t lft, rgt, par, sib, side
    cdef Py_ssize_t m = taxon - 1
    cdef Py_ssize_t n = m * 2 - 1
    cdef Py_ssize_t lnk = n
    cdef Py_ssize_t kay = n + 1
    cdef Py_ssize_t tag = preodr[itag]
    cdef Py_ssize_t iaft = itag + size
    cdef Py_ssize_t* node
    cdef size_t intsize = sizeof(Py_ssize_t)

    with nogil:
        if tag == 0:
            node = &tree[0, 0]
            lft = node[0]
            rgt = node[1]
            tree[lft, 2] = lnk
            tree[rgt, 2] = lnk
            node[0] = lnk
            node[1] = kay

            node = &tree[lnk, 0]
            node[0] = lft
            node[1] = rgt
            node[2] = 0
            node[3] = kay

            node = &tree[kay, 0]
            node[0] = 0
            node[1] = taxon
            node[2] = 0
            node[3] = lnk

            memmove(&preodr[2], &preodr[1], <size_t>((n - 1) * intsize))
            preodr[1] = lnk
            preodr[n + 1] = kay
        else:
            node = &tree[tag, 0]
            par = node[2]
            sib = node[3]
            side = 1 if tree[par, 0] != tag else 0
            tree[par, side] = lnk
            tree[sib, 3] = lnk
            node[2] = lnk
            node[3] = kay

            node = &tree[lnk, 0]
            node[0] = tag
            node[1] = kay
            node[2] = par
            node[3] = sib

            node = &tree[kay, 0]
            node[0] = 0
            node[1] = taxon
            node[2] = lnk
            node[3] = tag

            memmove(&preodr[iaft + 2], &preodr[iaft], <size_t>((n - iaft) * intsize))
            preodr[iaft + 1] = kay
            memmove(&preodr[itag + 1], &preodr[itag], <size_t>((iaft - itag) * intsize))
            preodr[itag] = lnk


def bal_lengths_d2(
    floating[::1] lens,
    floating[:, ::1] ad2,
    Py_ssize_t[:, ::1] tree,
):
    """Compute exact balanced branch lengths in O(n) using float64 intermediates."""
    cdef Py_ssize_t n = tree.shape[0]
    cdef Py_ssize_t node, left, sib
    cdef floating* ad2l = &ad2[0, 0]
    cdef floating* ad2u = &ad2[1, 0]
    cdef double val

    with nogil:
        for node in range(1, n):
            left = tree[node, 0]
            sib = tree[node, 3]
            if left == 0:
                val = 0.5 * (<double>ad2l[node] + <double>ad2u[node] - <double>ad2u[sib])
            else:
                val = 0.5 * (
                    <double>ad2u[node]
                    + <double>ad2l[node]
                    - <double>ad2u[sib]
                    - <double>ad2l[left]
                )
            lens[node] = <floating>val
        left = tree[0, 0]
        val = 0.5 * (<double>ad2u[left] + <double>ad2u[tree[0, 1]] - <double>ad2l[left])
        lens[0] = <floating>val


def bal_place_batch(
    const floating[:, ::1] dm_q_tile,
    Py_ssize_t n_q,
    const double[:, ::1] ad2,
    const Py_ssize_t[:, ::1] tree,
    const Py_ssize_t[::1] order,
    double[:, ::1] thr_adkl,
    double[:, ::1] thr_adku,
    double[:, ::1] thr_lens,
    Py_ssize_t[::1] out_edge,
    double[::1] out_delta_L,
    double[::1] out_pendant,
    double[::1] out_distal,
    double[::1] out_d_low,
    double[::1] out_d_up,
    bint parallel=False,
    int num_threads=1,
):
    """Exact fixed-backbone BME placement for a batch of `n_q` queries in parallel.

    Computes for each query `q` (whose distances to the `B` backbone taxa are in
    `dm_q_tile[q, 0..B-1]`):
      - `out_edge[q]`: optimal backbone node/edge ID `tag`
      - `out_delta_L[q]`: exact Pauplin tree-length increase of inserting `q` at `tag`
      - `out_pendant[q]`: exact pendant branch length of `q`
      - `out_distal[q]`: exact distal branch length along `tag`
      - `out_d_low[q]`: exact `delta(q, tag^L)`
      - `out_d_up[q]`: exact `delta(q, tag^U)`

    Returns `True` if any non-finite (NaN or Inf) distance was encountered in the batch.
    """
    cdef Py_ssize_t n = tree.shape[0]
    cdef Py_ssize_t stride_q = dm_q_tile.shape[1]
    cdef Py_ssize_t q, i, node, base, left, right, parent, sib, tag, tid
    cdef double length, min_len, d_0_low, dl0, d_low, d_up, d_uv
    cdef Py_ssize_t nan_count = 0

    cdef const floating* tile_0 = &dm_q_tile[0, 0]
    cdef const floating* dm_k
    cdef const double* ad2l = &ad2[0, 0]
    cdef const double* ad2u = &ad2[1, 0]
    cdef const Py_ssize_t* tree_p = &tree[0, 0]
    cdef const Py_ssize_t* order_p = &order[0]
    cdef double* adkl_0 = &thr_adkl[0, 0]
    cdef double* adku_0 = &thr_adku[0, 0]
    cdef double* lens_0 = &thr_lens[0, 0]
    cdef double* adkl
    cdef double* adku
    cdef double* lens_p
    cdef Py_ssize_t* oe_p = &out_edge[0]
    cdef double* odl_p = &out_delta_L[0]
    cdef double* op_p = &out_pendant[0]
    cdef double* od_p = &out_distal[0]
    cdef double* olow_p = &out_d_low[0]
    cdef double* oup_p = &out_d_up[0]
    cdef bint use_par = parallel and (num_threads > 1) and (n_q >= 2)

    d_0_low = 0.5 * (ad2u[tree_p[0]] + ad2u[tree_p[1]])

    for q in prange(
        n_q,
        nogil=True,
        schedule="static",
        use_threads_if=use_par,
        num_threads=num_threads,
    ):
        tid = _bmel_get_thread_num() if use_par else 0
        dm_k = tile_0 + q * stride_q
        adkl = adkl_0 + tid * n
        adku = adku_0 + tid * n
        lens_p = lens_0 + tid * n

        # Step 1a: Bottom-up adkl
        for i in range(n - 1, -1, -1):
            node = order_p[i]
            base = node << 2
            left = tree_p[base]
            right = tree_p[base + 1]
            if left == 0:
                adkl[node] = <double>dm_k[right]
            else:
                adkl[node] = 0.5 * (adkl[left] + adkl[right])

        # Step 1b + Step 2: Top-down adku + exact delta-L scan (preorder-first ties)
        adku[0] = <double>dm_k[0]
        lens_p[0] = 0.0
        min_len = 0.0
        tag = 0
        for i in range(1, n):
            node = order_p[i]
            base = node << 2
            parent = tree_p[base + 2]
            sib = tree_p[base + 3]
            adku[node] = 0.5 * (adku[parent] + adkl[sib])
            length = lens_p[parent] + (
                ad2u[sib] + adkl[node] - ad2l[node] - adku[parent]
            )
            lens_p[node] = length
            if length < min_len:
                min_len = length
                tag = node

        if not isfinite(adkl[0]) or not isfinite(adku[0]):
            nan_count += 1

        dl0 = 0.5 * (adkl[0] + adku[0] - d_0_low)
        d_low = adkl[tag]
        d_up = adku[tag]

        oe_p[q] = tag
        odl_p[q] = dl0 + 0.25 * min_len
        olow_p[q] = d_low
        oup_p[q] = d_up

        if tag == 0:
            d_uv = d_0_low
            op_p[q] = 0.5 * (d_low + d_up - d_uv)
            od_p[q] = 0.5 * (d_up + d_uv - d_low)
        else:
            d_uv = 0.5 * (ad2u[tag] + ad2l[tag])
            op_p[q] = 0.5 * (d_low + d_up - d_uv)
            left = tree_p[tag << 2]
            if left == 0:
                od_p[q] = 0.5 * (d_low + d_uv - d_up)
            else:
                od_p[q] = 0.5 * (d_low + d_uv - d_up - ad2l[left])

    return nan_count > 0
