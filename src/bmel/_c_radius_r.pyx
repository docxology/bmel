# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False

"""Cython kernels for Phase 2: Radius-R Sparse Delta_R Single-Pass Streaming BME.

Maintains a flat open-addressing hash table (`uint64` keys, `floating` values) storing
the exact key set of disjoint subtree pairs `{u, v}` with topological subtree distance
`2 <= dist_sub(u, v) <= R` (`R >= 2`), alongside the `(2, N)` `ad2` array for O(k)
Step 2 branch search and O(n) final branch lengths.

Properties:
- Strictly single-pass over input distances `dm[k, :k]` (zero Step 3 distance reads).
- Exact key-set closure: every insertion updates only the local radius-R ball around
  the insertion edge, evicting pairs crossing R -> R + 1.
- When `R >= m` (tree diameter), matches exact Desper & Gascuel (2002) BME bit-for-bit.
- For finite `R` (e.g., `R = 8, 10, 12`), boundary values near distance `R` omit
  ancestor contributions from beyond `R` (error O(2^{-(R-d+2)}) at distance `d`,
  attenuating to O(2^{-(R+1)}) at `ad2`).
"""

from cython cimport floating
from libc.stdint cimport uint64_t


cdef uint64_t _HT_EMPTY = <uint64_t>0
cdef uint64_t _HT_TOMB = <uint64_t>0xFFFFFFFFFFFFFFFFULL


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


cdef inline floating _ht_get(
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
            return vals[idx]
        if cur == _HT_EMPTY:
            return <floating>0.0
        idx = (idx + 1) & mask


cdef inline void _ht_set(
    uint64_t* keys,
    floating* vals,
    uint64_t mask,
    Py_ssize_t* n_live_p,
    Py_ssize_t* n_used_p,
    Py_ssize_t u,
    Py_ssize_t v,
    floating val,
) noexcept nogil:
    cdef uint64_t key = _pack_key(u, v)
    cdef uint64_t idx = _hash64(key) & mask
    cdef uint64_t cur
    cdef Py_ssize_t first_tomb = -1
    while True:
        cur = keys[idx]
        if cur == key:
            vals[idx] = val
            return
        if cur == _HT_EMPTY:
            if first_tomb >= 0:
                keys[first_tomb] = key
                vals[first_tomb] = val
                n_live_p[0] += 1
            else:
                keys[idx] = key
                vals[idx] = val
                n_live_p[0] += 1
                n_used_p[0] += 1
            return
        if cur == _HT_TOMB and first_tomb < 0:
            first_tomb = <Py_ssize_t>idx
        idx = (idx + 1) & mask


cdef inline void _ht_add(
    uint64_t* keys,
    floating* vals,
    uint64_t mask,
    Py_ssize_t u,
    Py_ssize_t v,
    floating delta,
) noexcept nogil:
    cdef uint64_t key = _pack_key(u, v)
    cdef uint64_t idx = _hash64(key) & mask
    cdef uint64_t cur
    while True:
        cur = keys[idx]
        if cur == key:
            vals[idx] += delta
            return
        if cur == _HT_EMPTY:
            return
        idx = (idx + 1) & mask


cdef inline void _ht_erase(
    uint64_t* keys,
    uint64_t mask,
    Py_ssize_t* n_live_p,
    Py_ssize_t u,
    Py_ssize_t v,
) noexcept nogil:
    cdef uint64_t key = _pack_key(u, v)
    cdef uint64_t idx = _hash64(key) & mask
    cdef uint64_t cur
    while True:
        cur = keys[idx]
        if cur == key:
            keys[idx] = _HT_TOMB
            n_live_p[0] -= 1
            return
        if cur == _HT_EMPTY:
            return
        idx = (idx + 1) & mask


def ht_init_triplet(
    uint64_t[::1] keys,
    floating[::1] vals,
    floating d01,
    floating d02,
    floating d12,
):
    """Insert initial 3-taxon tree pairs (0, 1), (0, 2), (1, 2) into an empty table."""
    cdef uint64_t* kp = &keys[0]
    cdef floating* vp = &vals[0]
    cdef uint64_t mask = <uint64_t>(keys.shape[0] - 1)
    cdef Py_ssize_t n_live = 0
    cdef Py_ssize_t n_used = 0
    with nogil:
        _ht_set(kp, vp, mask, &n_live, &n_used, 0, 1, d01)
        _ht_set(kp, vp, mask, &n_live, &n_used, 0, 2, d02)
        _ht_set(kp, vp, mask, &n_live, &n_used, 1, 2, d12)
    return n_live, n_used


def ht_rehash(
    const uint64_t[::1] old_keys,
    const floating[::1] old_vals,
    uint64_t[::1] new_keys,
    floating[::1] new_vals,
):
    """Rehash all live entries from `(old_keys, old_vals)` into zeroed `(new_keys, new_vals)`."""
    cdef Py_ssize_t old_cap = old_keys.shape[0]
    cdef uint64_t new_mask = <uint64_t>(new_keys.shape[0] - 1)
    cdef const uint64_t* okp = &old_keys[0]
    cdef const floating* ovp = &old_vals[0]
    cdef uint64_t* nkp = &new_keys[0]
    cdef floating* nvp = &new_vals[0]
    cdef Py_ssize_t i, n_live = 0
    cdef uint64_t key, idx

    with nogil:
        for i in range(old_cap):
            key = okp[i]
            if key != _HT_EMPTY and key != _HT_TOMB:
                idx = _hash64(key) & new_mask
                while nkp[idx] != _HT_EMPTY:
                    idx = (idx + 1) & new_mask
                nkp[idx] = key
                nvp[idx] = ovp[i]
                n_live += 1
    return n_live, n_live


def ht_extract_pairs(const uint64_t[::1] keys):
    """Return list of `(u, v)` live pairs in the hash table (for invariant testing)."""
    cdef Py_ssize_t cap = keys.shape[0]
    cdef Py_ssize_t i
    cdef uint64_t key
    out = []
    for i in range(cap):
        key = keys[i]
        if key != _HT_EMPTY and key != _HT_TOMB:
            out.append((<Py_ssize_t>(key >> 32), <Py_ssize_t>(key & <uint64_t>0xFFFFFFFFULL)))
    return out


def bal_radius_r_step3(
    Py_ssize_t n,
    Py_ssize_t itag,
    Py_ssize_t R,
    uint64_t[::1] keys,
    floating[::1] vals,
    Py_ssize_t n_live,
    Py_ssize_t n_used,
    floating[:, ::1] ad2,
    floating[:, ::1] adk,
    Py_ssize_t[:, ::1] tree,
    Py_ssize_t[::1] order,
    Py_ssize_t[::1] sizes,
    floating[::1] npots,
    # Preallocated local-ball scratch arrays
    Py_ssize_t[::1] ancs,
    Py_ssize_t[::1] dfs_node,
    Py_ssize_t[::1] dfs_depth,
    Py_ssize_t[::1] anc_stack,
    Py_ssize_t[::1] low_nodes,
    Py_ssize_t[::1] low_depths,
    Py_ssize_t[::1] up_nodes,
    Py_ssize_t[::1] up_dups,
    Py_ssize_t[::1] low_counts,
    Py_ssize_t[::1] low_offsets,
    Py_ssize_t[::1] low_sorted,
):
    """Step 3 for Radius-R Sparse Delta_R BME (zero distance-matrix reads!).

    Updates both the sparse hash table `(keys, vals)` (maintaining the exact set of
    pairs with `2 <= dist_sub(u, v) <= R`) and `ad2` / `sizes`, before `insert_taxon`.

    Returns `(n_live, n_used)`.
    """
    cdef Py_ssize_t tag = order[itag]
    cdef Py_ssize_t lnk = n
    cdef Py_ssize_t kay = n + 1
    cdef Py_ssize_t size = sizes[tag]
    cdef uint64_t mask = <uint64_t>(keys.shape[0] - 1)

    cdef uint64_t* kp = &keys[0]
    cdef floating* vp = &vals[0]
    cdef floating* ad2l = &ad2[0, 0]
    cdef floating* ad2u = &ad2[1, 0]
    cdef floating* adkl = &adk[0, 0]
    cdef floating* adku = &adk[1, 0]
    cdef Py_ssize_t* tree_p = &tree[0, 0]
    cdef Py_ssize_t* sizes_p = &sizes[0]
    cdef floating* npots_p = &npots[0]

    cdef Py_ssize_t* ancs_p = &ancs[0]
    cdef Py_ssize_t* dn_p = &dfs_node[0]
    cdef Py_ssize_t* dd_p = &dfs_depth[0]
    cdef Py_ssize_t* as_p = &anc_stack[0]
    cdef Py_ssize_t* ln_p = &low_nodes[0]
    cdef Py_ssize_t* ld_p = &low_depths[0]
    cdef Py_ssize_t* un_p = &up_nodes[0]
    cdef Py_ssize_t* ud_p = &up_dups[0]
    cdef Py_ssize_t* lc_p = &low_counts[0]
    cdef Py_ssize_t* lo_p = &low_offsets[0]
    cdef Py_ssize_t* ls_p = &low_sorted[0]

    cdef Py_ssize_t sp, b, h, left, right, base, p, a, lvl, max_hc
    cdef Py_ssize_t cur, anc, cuz, n_anc_ball, n_low, n_up, d_up, i, j, start_l, end_l, pos
    cdef Py_ssize_t par, sib
    cdef floating cell, diff_b, val_lnk, d0l, d0r, old_u, old_l, delta

    with nogil:
        sizes_p[kay] = 1

        # =====================================================================
        # Case 0: Insertion onto the root branch (`itag == 0`, `tag == 0`).
        # =====================================================================
        if itag == 0:
            left = tree_p[0]
            right = tree_p[1]
            d0l = _ht_get(kp, vp, mask, 0, left)
            d0r = _ht_get(kp, vp, mask, 0, right)

            # New pairs around root 0
            ad2u[kay] = adku[0]
            _ht_set(kp, vp, mask, &n_live, &n_used, 0, kay, adku[0])
            ad2l[lnk] = ad2l[kay] = adkl[0]
            _ht_set(kp, vp, mask, &n_live, &n_used, lnk, kay, adkl[0])
            ad2u[lnk] = <floating>0.5 * (d0l + d0r)
            _ht_set(kp, vp, mask, &n_live, &n_used, 0, lnk, ad2u[lnk])

            # Local DFS below root 0 up to depth h <= R - 1
            sp = 0
            dn_p[sp] = right
            dd_p[sp] = 1
            sp += 1
            dn_p[sp] = left
            dd_p[sp] = 1
            sp += 1

            while sp > 0:
                sp -= 1
                b = dn_p[sp]
                h = dd_p[sp]
                as_p[h - 1] = b

                cell = _ht_get(kp, vp, mask, 0, b)
                diff_b = adkl[b] - cell

                if h + 2 <= R:
                    _ht_set(kp, vp, mask, &n_live, &n_used, kay, b, adkl[b])
                val_lnk = <floating>0.5 * (adkl[b] + cell)
                _ht_set(kp, vp, mask, &n_live, &n_used, lnk, b, val_lnk)
                if h == 1:
                    ad2u[b] = val_lnk
                if h + 2 > R:
                    _ht_erase(kp, mask, &n_live, 0, b)

                # Strict ancestors a = as_p[p] (depth h_a = p + 1) vs b
                for p in range(h - 1):
                    a = as_p[p]
                    delta = npots_p[p + 2] * diff_b
                    _ht_add(kp, vp, mask, a, b, delta)
                    if p == h - 2:
                        ad2u[b] += delta

                if h < R - 1:
                    base = b << 2
                    left = tree_p[base]
                    if left != 0:
                        dn_p[sp] = tree_p[base + 1]
                        dd_p[sp] = h + 1
                        sp += 1
                        dn_p[sp] = left
                        dd_p[sp] = h + 1
                        sp += 1

            sizes_p[0] = n + 2
            sizes_p[lnk] = n

        # =====================================================================
        # Case 1: Regular insertion onto edge `(tag, par)` (`itag > 0`).
        # =====================================================================
        else:
            par = tree_p[(tag << 2) + 2]
            sib = tree_p[(tag << 2) + 3]

            # -----------------------------------------------------------------
            # 1) Local DFS strictly inside T_low (depths h = 1 .. R - 1 below tag)
            # -----------------------------------------------------------------
            n_low = 0
            base = tag << 2
            left = tree_p[base]
            if left != 0 and R >= 2:
                sp = 0
                dn_p[sp] = tree_p[base + 1]
                dd_p[sp] = 1
                sp += 1
                dn_p[sp] = left
                dd_p[sp] = 1
                sp += 1

                while sp > 0:
                    sp -= 1
                    b = dn_p[sp]
                    h = dd_p[sp]
                    as_p[h - 1] = b

                    # Record for cross-edge eviction (only h <= R - 2 can have h + d_up == R with d_up >= 2)
                    if h <= R - 2:
                        ln_p[n_low] = b
                        ld_p[n_low] = h
                        n_low += 1

                    cell = _ht_get(kp, vp, mask, tag, b)
                    diff_b = adkl[b] - cell

                    if h + 2 <= R:
                        _ht_set(kp, vp, mask, &n_live, &n_used, kay, b, adkl[b])
                        _ht_set(kp, vp, mask, &n_live, &n_used, lnk, b, cell)
                    val_lnk = <floating>0.5 * (adkl[b] + cell)
                    _ht_set(kp, vp, mask, &n_live, &n_used, tag, b, val_lnk)
                    if h == 1:
                        ad2u[b] = val_lnk

                    # Strict ancestors a = as_p[p] (depth h_a = p + 1) inside T_low vs b
                    for p in range(h - 1):
                        a = as_p[p]
                        delta = npots_p[p + 2] * diff_b
                        _ht_add(kp, vp, mask, a, b, delta)
                        if p == h - 2:
                            ad2u[b] += delta

                    if h < R - 1:
                        base = b << 2
                        left = tree_p[base]
                        if left != 0:
                            dn_p[sp] = tree_p[base + 1]
                            dd_p[sp] = h + 1
                            sp += 1
                            dn_p[sp] = left
                            dd_p[sp] = h + 1
                            sp += 1

            # -----------------------------------------------------------------
            # 2) Walk spine upward: up to R - 1 ancestors for Delta_R, plus
            #    exact `sizes[anc] += 2` all the way to root 0!
            # -----------------------------------------------------------------
            old_u = ad2u[tag]
            old_l = ad2l[tag]

            n_anc_ball = 0
            n_up = 0
            cur = tag
            lvl = 0
            while cur != 0:
                anc = tree_p[(cur << 2) + 2]
                sizes_p[anc] += 2

                if lvl <= R - 2:
                    ancs_p[lvl] = anc
                    n_anc_ball = lvl + 1
                    d_up = lvl + 2

                    # Record anc for cross-edge eviction (if d_up <= R - 1)
                    if d_up <= R - 1:
                        un_p[n_up] = anc
                        ud_p[n_up] = d_up
                        n_up += 1

                    cell = _ht_get(kp, vp, mask, tag, anc)
                    diff_b = adku[anc] - cell

                    if d_up + 1 <= R:
                        _ht_set(kp, vp, mask, &n_live, &n_used, kay, anc, adku[anc])
                    val_lnk = <floating>0.5 * (adku[anc] + cell)
                    _ht_set(kp, vp, mask, &n_live, &n_used, lnk, anc, val_lnk)
                    if lvl == 0:
                        ad2u[lnk] = val_lnk
                    if d_up + 1 > R:
                        _ht_erase(kp, mask, &n_live, tag, anc)

                    # Previous spine ancestors ancs[j] (0 <= j < lvl) vs anc
                    for j in range(lvl):
                        a = ancs_p[j]
                        delta = npots_p[j + 2] * diff_b
                        _ht_add(kp, vp, mask, a, anc, delta)
                        if j == lvl - 1:
                            ad2u[a] += delta

                    # Local DFS inside cousin clade `cuz = sib(cur)` up to depth max_hc = R - 2 - lvl
                    cuz = tree_p[(cur << 2) + 3]
                    max_hc = R - 2 - lvl
                    sp = 0
                    dn_p[sp] = cuz
                    dd_p[sp] = 0
                    sp += 1

                    while sp > 0:
                        sp -= 1
                        b = dn_p[sp]
                        h = dd_p[sp]
                        as_p[h] = b
                        d_up = lvl + h + 2

                        if d_up <= R - 1:
                            un_p[n_up] = b
                            ud_p[n_up] = d_up
                            n_up += 1

                        cell = _ht_get(kp, vp, mask, tag, b)
                        diff_b = adkl[b] - cell

                        if d_up + 1 <= R:
                            _ht_set(kp, vp, mask, &n_live, &n_used, kay, b, adkl[b])
                        val_lnk = <floating>0.5 * (adkl[b] + cell)
                        _ht_set(kp, vp, mask, &n_live, &n_used, lnk, b, val_lnk)
                        if lvl == 0 and h == 0:
                            ad2l[lnk] = ad2l[b] = val_lnk
                        if d_up + 1 > R:
                            _ht_erase(kp, mask, &n_live, tag, b)

                        # Previous spine ancestors ancs[j] (0 <= j < lvl) vs b
                        for j in range(lvl):
                            a = ancs_p[j]
                            delta = npots_p[j + 2] * diff_b
                            _ht_add(kp, vp, mask, a, b, delta)
                            if j == lvl - 1 and h == 0:
                                ad2l[a] = ad2l[b] = ad2l[b] + delta

                        # Strict ancestors a = as_p[p] (0 <= p < h) inside cousin clade vs b
                        for p in range(h):
                            a = as_p[p]
                            delta = npots_p[p + lvl + 2] * diff_b
                            _ht_add(kp, vp, mask, a, b, delta)
                            if p == h - 1:
                                ad2u[b] += delta

                        if h < max_hc:
                            base = b << 2
                            left = tree_p[base]
                            if left != 0:
                                dn_p[sp] = tree_p[base + 1]
                                dd_p[sp] = h + 1
                                sp += 1
                                dn_p[sp] = left
                                dd_p[sp] = h + 1
                                sp += 1

                cur = anc
                lvl += 1

            # -----------------------------------------------------------------
            # 3) Insert the 3 local distant-2 pairs around `(tag, lnk, kay)`
            # -----------------------------------------------------------------
            ad2u[kay] = adku[tag]
            _ht_set(kp, vp, mask, &n_live, &n_used, lnk, kay, adku[tag])
            ad2l[tag] = ad2l[kay] = adkl[tag]
            _ht_set(kp, vp, mask, &n_live, &n_used, tag, kay, adkl[tag])
            ad2u[tag] = <floating>0.5 * (old_u + old_l)
            _ht_set(kp, vp, mask, &n_live, &n_used, tag, lnk, ad2u[tag])

            sizes_p[lnk] = size + 2

            # -----------------------------------------------------------------
            # 4) Evict cross-edge pairs (x in T_low, y in T_up) with h_x + d_up == R
            #    (their distance just increased from R to R + 1)
            # -----------------------------------------------------------------
            if n_low > 0 and n_up > 0:
                # Bucket-sort low_nodes by depth h in [1 .. R - 2] in O(n_low + R)
                for h in range(R):
                    lc_p[h] = 0
                for i in range(n_low):
                    lc_p[ld_p[i]] += 1
                pos = 0
                for h in range(R):
                    lo_p[h] = pos
                    pos += lc_p[h]
                    lc_p[h] = lo_p[h]
                for i in range(n_low):
                    h = ld_p[i]
                    ls_p[lc_p[h]] = ln_p[i]
                    lc_p[h] += 1

                for i in range(n_up):
                    a = un_p[i]
                    h = R - ud_p[i]  # target h_x in [1 .. R - 2]
                    if 1 <= h <= R - 2:
                        start_l = lo_p[h]
                        end_l = lc_p[h]
                        for j in range(start_l, end_l):
                            _ht_erase(kp, mask, &n_live, ls_p[j], a)

    return n_live, n_used
