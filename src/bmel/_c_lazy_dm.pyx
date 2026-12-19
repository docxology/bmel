# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False

"""Portable Cython + OpenMP kernels for `LazyDistanceMatrix` and fast `align_dists`.

Design principles:
- 100% portable Cython + OpenMP operating directly on NumPy memoryviews (same style
  as `skbio.tree._c_me.pyx`, zero custom C structs, zero hand-written SIMD intrinsics).
- DNA/RNA alignments use a transient 3-bitplane `uint64` representation `(b0, b1, valid)`
  (or 2-bitplane `(b0, b1)` when `shared_by_all=True`), processing 64 alignment sites
  per bitwise operation + hardware popcount while handling gaps, `N`, and degenerate
  symbols identically to `skbio.sequence.distance` (`alphabet="canonical"`).
- Protein alignments use a 1-byte canonical `uint8` recoding (`0` = invalid, `1..20` =
  canonical amino acids) with branchless chunked accumulation that GCC/Clang
  auto-vectorize cleanly across SSE2/AVX2/AVX-512/NEON.
"""

from cython cimport floating
from cython.parallel cimport prange
from libc.math cimport isnan, log, pow, sqrt, NAN
from libc.stdint cimport int32_t, int64_t, uint8_t, uint64_t
from libc.string cimport memcpy


cdef extern from *:
    """
    #ifdef _OPENMP
        #include <omp.h>
        static inline int _lazy_get_max_threads(void) { return omp_get_max_threads(); }
    #else
        static inline int _lazy_get_max_threads(void) { return 1; }
    #endif

    #if defined(__GNUC__) || defined(__clang__)
        static inline int _bmel_popcnt64(unsigned long long x) {
            return __builtin_popcountll(x);
        }
    #elif defined(_MSC_VER) && defined(_M_X64)
        #include <intrin.h>
        static inline int _bmel_popcnt64(unsigned long long x) {
            return (int)__popcnt64(x);
        }
    #else
        static inline int _bmel_popcnt64(unsigned long long x) {
            x = x - ((x >> 1) & 0x5555555555555555ULL);
            x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
            return (int)((((x + (x >> 4)) & 0x0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
        }
    #endif
    """
    int _lazy_get_max_threads() noexcept nogil
    int _bmel_popcnt64(unsigned long long x) noexcept nogil


# Metric codes shared with `_lazy_dm.py`
METRIC_PDIST = 0
METRIC_JC69 = 1
METRIC_K2P = 2
METRIC_F81 = 3
METRIC_JC20 = 4
METRIC_HAMMING = 5

cdef int _METRIC_PDIST = 0
cdef int _METRIC_JC69 = 1
cdef int _METRIC_K2P = 2
cdef int _METRIC_F81 = 3
cdef int _METRIC_JC20 = 4
cdef int _METRIC_HAMMING = 5

# Feature/embedding metric codes
FEAT_SQEUCLIDEAN = 0
FEAT_EUCLIDEAN = 1
FEAT_COSINE = 2

cdef int _FEAT_SQEUCLIDEAN = 0
cdef int _FEAT_EUCLIDEAN = 1
cdef int _FEAT_COSINE = 2

# Strip width for L1-resident target-sequence reuse in `row_block`
cdef Py_ssize_t _STRIP_COLS = 32


def get_max_threads():
    """Return the maximum number of OpenMP threads available."""
    return _lazy_get_max_threads()


# =============================================================================
# Metric conversion helpers (exact parity with skbio.sequence.distance)
# =============================================================================

cdef inline double _p_to_dist(
    Py_ssize_t n_diff,
    Py_ssize_t n_valid,
    int metric_code,
    double coef,
    double gamma,
    double max_dist,
) noexcept nogil:
    cdef double p, x, d
    if n_valid == 0:
        return max_dist
    if metric_code == _METRIC_HAMMING:
        # coef > 0 encodes proportion=True, coef <= 0 encodes raw count
        d = (<double>n_diff) / (<double>n_valid) if coef > 0.0 else <double>n_diff
        if not isnan(max_dist) and d > max_dist:
            return max_dist
        return d
    if n_diff == 0:
        if metric_code == _METRIC_PDIST or coef > 0.0:
            return 0.0
        return max_dist
    p = (<double>n_diff) / (<double>n_valid)
    if metric_code == _METRIC_PDIST:
        if not isnan(max_dist) and p > max_dist:
            return max_dist
        return p
    # JC69 (coef=0.75), JC20 (coef=0.95), or F81 (coef=1 - sum(pi^2))
    if not (coef > 0.0):
        return max_dist
    x = 1.0 - (<double>n_diff) / (coef * <double>n_valid)
    if x <= 0.0:
        return max_dist
    if gamma <= 0.0:
        d = -coef * log(x)
    else:
        d = coef * gamma * (pow(x, -1.0 / gamma) - 1.0)
    if not isnan(max_dist) and d > max_dist:
        return max_dist
    return d


cdef inline double _k2p_to_dist(
    Py_ssize_t n_ts,
    Py_ssize_t n_tv,
    Py_ssize_t n_valid,
    double gamma,
    double max_dist,
) noexcept nogil:
    cdef double L, P, Q, a, b, d
    if n_valid == 0:
        return max_dist
    if n_ts == 0 and n_tv == 0:
        return 0.0
    # Exact integer saturation check: avoids IEEE-754 rounding yielding +5.5e-17
    # when 1 - 2P - Q == 0 (e.g., n_valid=3, n_ts=1, n_tv=1).
    if 2 * n_ts + n_tv >= n_valid or 2 * n_tv >= n_valid:
        return max_dist
    L = <double>n_valid
    P = (<double>n_ts) / L
    Q = (<double>n_tv) / L
    a = 1.0 - 2.0 * P - Q
    b = 1.0 - 2.0 * Q
    if a <= 0.0 or b <= 0.0:
        return max_dist
    if gamma <= 0.0:
        d = -0.5 * log(a) - 0.25 * log(b)
    else:
        d = 0.5 * gamma * (pow(a, -1.0 / gamma) + 0.5 * pow(b, -1.0 / gamma) - 1.5)
    if not isnan(max_dist) and d > max_dist:
        return max_dist
    return d


# =============================================================================
# DNA / RNA Bit-Plane Packing & Column Pruning
# =============================================================================
# Lookup table values (`uint8`):
#   0 = invalid (gap, N, degenerate, unknown)
#   4 = A (v=1, b1=0, b0=0) -> binary 100
#   5 = G (v=1, b1=0, b0=1) -> binary 101
#   6 = C (v=1, b1=1, b0=0) -> binary 110
#   7 = T/U (v=1, b1=1, b0=1) -> binary 111
# Bits: bit0 = b0, bit1 = b1, bit2 = valid (v).

def pack_dna_row(
    const uint8_t[::1] seq_bytes,
    const uint8_t[::1] lut,
    uint64_t[:, ::1] row_planes,
    int32_t[::1] col_valid_counts,
    int64_t[::1] base_counts,
):
    """Pack one ASCII DNA/RNA sequence into `row_planes` of shape `(3, W)`.

    Also accumulates per-column valid counts into `col_valid_counts` (length L) and
    canonical A/C/G/T base counts into `base_counts` (length 4, order A, C, G, T).
    """
    cdef Py_ssize_t L = seq_bytes.shape[0]
    cdef Py_ssize_t W = row_planes.shape[1]
    if L == 0 or W == 0:
        return
    cdef Py_ssize_t w, s, bit
    cdef uint64_t wb0, wb1, wv, mask
    cdef uint8_t code
    cdef const uint8_t* sp = &seq_bytes[0]
    cdef const uint8_t* lp = &lut[0]
    cdef uint64_t* b0p = &row_planes[0, 0]
    cdef uint64_t* b1p = &row_planes[1, 0]
    cdef uint64_t* vp = &row_planes[2, 0]
    cdef int32_t* cvp = &col_valid_counts[0]
    cdef int64_t* bcp = &base_counts[0]
    cdef int64_t c_a = 0, c_c = 0, c_g = 0, c_t = 0

    with nogil:
        s = 0
        for w in range(W):
            wb0 = 0
            wb1 = 0
            wv = 0
            mask = 1
            for bit in range(64):
                if s >= L:
                    break
                code = lp[sp[s]]
                if code != 0:
                    wv |= mask
                    if code & 1:
                        wb0 |= mask
                    if code & 2:
                        wb1 |= mask
                    cvp[s] += 1
                    # Map code {4:A, 5:G, 6:C, 7:T} to {0:A, 1:C, 2:G, 3:T}
                    if code == 4:
                        c_a += 1
                    elif code == 6:
                        c_c += 1
                    elif code == 5:
                        c_g += 1
                    else:
                        c_t += 1
                mask <<= 1
                s += 1
            b0p[w] = wb0
            b1p[w] = wb1
            vp[w] = wv

        bcp[0] += c_a
        bcp[1] += c_c
        bcp[2] += c_g
        bcp[3] += c_t


def pack_dna_2d(
    const uint8_t[:, ::1] seqs,
    const uint8_t[::1] lut,
    const Py_ssize_t[::1] kept_cols,
    uint64_t[:, :, ::1] planes,
    bint store_valid,
    int num_threads,
):
    """Pack a 2D `(n, L_raw)` ASCII array into `(n, n_planes, W)` bit-planes in parallel."""
    cdef Py_ssize_t n = seqs.shape[0]
    cdef Py_ssize_t L_raw = seqs.shape[1]
    cdef Py_ssize_t L = kept_cols.shape[0]
    cdef Py_ssize_t W = planes.shape[2]
    if L == 0 or n == 0 or L_raw == 0 or W == 0:
        return
    cdef Py_ssize_t i, w, s, bit
    cdef uint64_t wb0, wb1, wv, mask
    cdef uint8_t code
    cdef const uint8_t* seqs_0 = &seqs[0, 0]
    cdef const uint8_t* sp
    cdef const uint8_t* lp = &lut[0]
    cdef const Py_ssize_t* kp = &kept_cols[0]
    cdef uint64_t* planes_0 = &planes[0, 0, 0]
    cdef Py_ssize_t row_stride = planes.shape[1] * W
    cdef uint64_t* b0p
    cdef uint64_t* b1p
    cdef uint64_t* vp
    cdef bint use_par = (num_threads > 1) and (n * L >= 131072)

    for i in prange(n, nogil=True, num_threads=num_threads, use_threads_if=use_par):
        sp = seqs_0 + i * L_raw
        b0p = planes_0 + i * row_stride
        b1p = b0p + W
        vp = b1p + W
        s = 0
        for w in range(W):
            wb0 = 0
            wb1 = 0
            wv = 0
            mask = 1
            for bit in range(64):
                if s >= L:
                    break
                code = lp[sp[kp[s]]]
                if code != 0:
                    wv = wv | mask
                    if code & 1:
                        wb0 = wb0 | mask
                    if code & 2:
                        wb1 = wb1 | mask
                mask = mask << 1
                s = s + 1
            b0p[w] = wb0
            b1p[w] = wb1
            if store_valid:
                vp[w] = wv


def compact_dna_bitplanes(
    const uint64_t[:, :, ::1] src_planes,
    const Py_ssize_t[::1] kept_cols,
    uint64_t[:, :, ::1] dst_planes,
    bint store_valid,
    int num_threads,
):
    """Extract `kept_cols` from `(n, 3, W_src)` bit-planes into `(n, n_dst, W_dst)`."""
    cdef Py_ssize_t n = src_planes.shape[0]
    cdef Py_ssize_t W_src = src_planes.shape[2]
    cdef Py_ssize_t L_dst = kept_cols.shape[0]
    cdef Py_ssize_t W_dst = dst_planes.shape[2]
    if L_dst == 0 or n == 0 or W_src == 0 or W_dst == 0:
        return
    cdef Py_ssize_t src_stride = src_planes.shape[1] * W_src
    cdef Py_ssize_t dst_stride = dst_planes.shape[1] * W_dst
    cdef const uint64_t* src_0 = &src_planes[0, 0, 0]
    cdef uint64_t* dst_0 = &dst_planes[0, 0, 0]
    cdef const Py_ssize_t* kp = &kept_cols[0]
    cdef Py_ssize_t i, w, s, bit, col, sw, sb
    cdef uint64_t wb0, wb1, wv, mask
    cdef const uint64_t* sb0
    cdef const uint64_t* sb1
    cdef const uint64_t* sv
    cdef uint64_t* db0
    cdef uint64_t* db1
    cdef uint64_t* dv
    cdef bint use_par = (num_threads > 1) and (n * L_dst >= 131072)

    for i in prange(n, nogil=True, num_threads=num_threads, use_threads_if=use_par):
        sb0 = src_0 + i * src_stride
        sb1 = sb0 + W_src
        sv = sb1 + W_src
        db0 = dst_0 + i * dst_stride
        db1 = db0 + W_dst
        dv = db1 + W_dst
        s = 0
        for w in range(W_dst):
            wb0 = 0
            wb1 = 0
            wv = 0
            mask = 1
            for bit in range(64):
                if s >= L_dst:
                    break
                col = kp[s]
                sw = col >> 6
                sb = col & 63
                if (sv[sw] >> sb) & 1:
                    wv = wv | mask
                    if (sb0[sw] >> sb) & 1:
                        wb0 = wb0 | mask
                    if (sb1[sw] >> sb) & 1:
                        wb1 = wb1 | mask
                mask = mask << 1
                s = s + 1
            db0[w] = wb0
            db1[w] = wb1
            if store_valid:
                dv[w] = wv


# =============================================================================
# DNA / RNA Pairwise Distance Kernels (3-bitplane / 2-bitplane uint64)
# =============================================================================

cdef inline double _dna_pair_dist(
    const uint64_t* b0_i,
    const uint64_t* b1_i,
    const uint64_t* v_i,
    const uint64_t* b0_j,
    const uint64_t* b1_j,
    const uint64_t* v_j,
    Py_ssize_t W,
    Py_ssize_t n_sites,
    bint has_valid,
    int metric_code,
    double coef,
    double gamma,
    double nan_fill,
) noexcept nogil:
    cdef Py_ssize_t w
    cdef Py_ssize_t n_valid = 0
    cdef Py_ssize_t n_diff = 0
    cdef Py_ssize_t n_ts = 0
    cdef Py_ssize_t n_tv = 0
    cdef uint64_t val, d0, d1, diff, tv

    if metric_code != _METRIC_K2P:
        if has_valid:
            for w in range(W):
                val = v_i[w] & v_j[w]
                diff = ((b0_i[w] ^ b0_j[w]) | (b1_i[w] ^ b1_j[w])) & val
                n_valid += _bmel_popcnt64(val)
                n_diff += _bmel_popcnt64(diff)
            return _p_to_dist(n_diff, n_valid, metric_code, coef, gamma, nan_fill)
        else:
            for w in range(W):
                diff = (b0_i[w] ^ b0_j[w]) | (b1_i[w] ^ b1_j[w])
                n_diff += _bmel_popcnt64(diff)
            return _p_to_dist(n_diff, n_sites, metric_code, coef, gamma, nan_fill)
    else:
        if has_valid:
            for w in range(W):
                val = v_i[w] & v_j[w]
                d0 = b0_i[w] ^ b0_j[w]
                d1 = b1_i[w] ^ b1_j[w]
                tv = d1 & val
                n_valid += _bmel_popcnt64(val)
                n_tv += _bmel_popcnt64(tv)
                n_ts += _bmel_popcnt64(d0 & (~d1) & val)
            return _k2p_to_dist(n_ts, n_tv, n_valid, gamma, nan_fill)
        else:
            for w in range(W):
                d0 = b0_i[w] ^ b0_j[w]
                d1 = b1_i[w] ^ b1_j[w]
                n_tv += _bmel_popcnt64(d1)
                n_ts += _bmel_popcnt64(d0 & (~d1))
            return _k2p_to_dist(n_ts, n_tv, n_sites, gamma, nan_fill)


def dna_pair_dist(
    const uint64_t[:, :, ::1] planes,
    bint has_valid,
    Py_ssize_t n_sites,
    Py_ssize_t row,
    Py_ssize_t col,
    int metric_code,
    double coef,
    double gamma,
    double nan_fill = NAN,
):
    """Compute scalar distance `d(row, col)` in O(W) time."""
    if row == col:
        return 0.0
    cdef Py_ssize_t W = planes.shape[2]
    if n_sites == 0 or W == 0:
        return nan_fill
    cdef Py_ssize_t row_stride = planes.shape[1] * W
    cdef const uint64_t* planes_0 = &planes[0, 0, 0]
    cdef const uint64_t* b0_i = planes_0 + row * row_stride
    cdef const uint64_t* b1_i = b0_i + W
    cdef const uint64_t* v_i = b1_i + W if has_valid else NULL
    cdef const uint64_t* b0_j = planes_0 + col * row_stride
    cdef const uint64_t* b1_j = b0_j + W
    cdef const uint64_t* v_j = b1_j + W if has_valid else NULL
    return _dna_pair_dist(
        b0_i, b1_i, v_i, b0_j, b1_j, v_j,
        W, n_sites, has_valid, metric_code, coef, gamma, nan_fill,
    )


def dna_row_prefix(
    const uint64_t[:, :, ::1] planes,
    bint has_valid,
    Py_ssize_t n_sites,
    Py_ssize_t row,
    Py_ssize_t stop_col,
    floating[::1] out,
    int metric_code,
    double coef,
    double gamma,
    int num_threads,
    double nan_fill = NAN,
):
    """Compute `out[0..stop_col-1] = d(row, 0..stop_col-1)` for bit-plane DNA/RNA."""
    cdef Py_ssize_t W = planes.shape[2]
    cdef Py_ssize_t row_stride = planes.shape[1] * W
    cdef Py_ssize_t j
    if stop_col <= 0:
        return
    cdef floating* out_p = &out[0]
    if n_sites == 0 or W == 0:
        for j in range(stop_col):
            out_p[j] = <floating>0.0 if j == row else <floating>nan_fill
        return

    cdef const uint64_t* planes_0 = &planes[0, 0, 0]
    cdef const uint64_t* b0_i = planes_0 + row * row_stride
    cdef const uint64_t* b1_i = b0_i + W
    cdef const uint64_t* v_i = b1_i + W if has_valid else NULL
    cdef const uint64_t* b0_j
    cdef const uint64_t* b1_j
    cdef const uint64_t* v_j
    cdef bint use_par = (num_threads > 1) and (stop_col * W >= 8192) and (stop_col >= num_threads * 4)

    for j in prange(stop_col, nogil=True, num_threads=num_threads, use_threads_if=use_par):
        if j == row:
            out_p[j] = <floating>0.0
        else:
            b0_j = planes_0 + j * row_stride
            b1_j = b0_j + W
            v_j = b1_j + W if has_valid else NULL
            out_p[j] = <floating>_dna_pair_dist(
                b0_i, b1_i, v_i, b0_j, b1_j, v_j,
                W, n_sites, has_valid, metric_code, coef, gamma, nan_fill,
            )


def dna_row_block(
    const uint64_t[:, :, ::1] planes,
    bint has_valid,
    Py_ssize_t n_sites,
    const Py_ssize_t[::1] rows,
    Py_ssize_t n_rows,
    Py_ssize_t stop_col,
    floating[:, ::1] out,
    int metric_code,
    double coef,
    double gamma,
    int num_threads,
    double nan_fill = NAN,
):
    """Compute `out[a, j] = d(rows[a], j)` with L1-friendly strip tiling over columns."""
    cdef Py_ssize_t W = planes.shape[2]
    cdef Py_ssize_t row_stride = planes.shape[1] * W
    cdef Py_ssize_t out_stride = out.shape[1]
    cdef Py_ssize_t n_strips, istrip, j0, j1, j, a, r
    cdef floating* out_row
    if n_rows <= 0 or stop_col <= 0:
        return
    cdef const Py_ssize_t* rows_p = &rows[0]
    cdef floating* out_0 = &out[0, 0]
    if n_sites == 0 or W == 0:
        for a in range(n_rows):
            r = rows_p[a]
            out_row = out_0 + a * out_stride
            for j in range(stop_col):
                out_row[j] = <floating>0.0 if j == r else <floating>nan_fill
        return

    cdef const uint64_t* planes_0 = &planes[0, 0, 0]
    cdef const uint64_t* b0_i
    cdef const uint64_t* b1_i
    cdef const uint64_t* v_i
    cdef const uint64_t* b0_j
    cdef const uint64_t* b1_j
    cdef const uint64_t* v_j
    cdef bint use_par

    n_strips = (stop_col + _STRIP_COLS - 1) // _STRIP_COLS
    use_par = (num_threads > 1) and (n_rows * stop_col * W >= 8192) and (n_strips >= 2)

    for istrip in prange(
        n_strips, nogil=True, num_threads=num_threads, use_threads_if=use_par
    ):
        j0 = istrip * _STRIP_COLS
        j1 = j0 + _STRIP_COLS
        if j1 > stop_col:
            j1 = stop_col
        for a in range(n_rows):
            r = rows_p[a]
            b0_i = planes_0 + r * row_stride
            b1_i = b0_i + W
            v_i = b1_i + W if has_valid else NULL
            out_row = out_0 + a * out_stride
            for j in range(j0, j1):
                if j == r:
                    out_row[j] = <floating>0.0
                else:
                    b0_j = planes_0 + j * row_stride
                    b1_j = b0_j + W
                    v_j = b1_j + W if has_valid else NULL
                    out_row[j] = <floating>_dna_pair_dist(
                        b0_i, b1_i, v_i, b0_j, b1_j, v_j,
                        W, n_sites, has_valid, metric_code, coef, gamma, nan_fill,
                    )


def dna_cross_block(
    const uint64_t[:, :, ::1] row_planes,
    const uint64_t[:, :, ::1] col_planes,
    bint has_valid,
    Py_ssize_t n_sites,
    const Py_ssize_t[::1] rows,
    const Py_ssize_t[::1] cols,
    Py_ssize_t n_rows,
    Py_ssize_t n_cols,
    floating[:, ::1] out,
    int metric_code,
    double coef,
    double gamma,
    int num_threads,
    double nan_fill = NAN,
):
    """Compute `out[a, j] = d(row_planes[rows[a]], col_planes[j])` with zero copy of rows.

    `col_planes` holds the contiguous pre-sliced column sequences corresponding
    to global indices `cols[0..n_cols-1]` (staying L3-cache-resident across tiles).
    """
    cdef Py_ssize_t W = row_planes.shape[2]
    cdef Py_ssize_t row_stride = row_planes.shape[1] * W
    cdef Py_ssize_t out_stride = out.shape[1]
    cdef Py_ssize_t n_strips, istrip, j0, j1, j, a, r
    cdef floating* out_row
    if n_rows <= 0 or n_cols <= 0:
        return
    cdef const Py_ssize_t* rows_p = &rows[0]
    cdef const Py_ssize_t* cols_p = &cols[0]
    cdef floating* out_0 = &out[0, 0]
    if n_sites == 0 or W == 0:
        for a in range(n_rows):
            r = rows_p[a]
            out_row = out_0 + a * out_stride
            for j in range(n_cols):
                out_row[j] = <floating>0.0 if cols_p[j] == r else <floating>nan_fill
        return

    cdef const uint64_t* rplanes_0 = &row_planes[0, 0, 0]
    cdef const uint64_t* cplanes_0 = &col_planes[0, 0, 0]
    cdef const uint64_t* b0_i
    cdef const uint64_t* b1_i
    cdef const uint64_t* v_i
    cdef const uint64_t* b0_j
    cdef const uint64_t* b1_j
    cdef const uint64_t* v_j
    cdef bint use_par

    n_strips = (n_cols + _STRIP_COLS - 1) // _STRIP_COLS
    use_par = (num_threads > 1) and (n_rows * n_cols * W >= 8192) and (n_strips >= 2)

    for istrip in prange(
        n_strips, nogil=True, num_threads=num_threads, use_threads_if=use_par
    ):
        j0 = istrip * _STRIP_COLS
        j1 = j0 + _STRIP_COLS
        if j1 > n_cols:
            j1 = n_cols
        for a in range(n_rows):
            r = rows_p[a]
            b0_i = rplanes_0 + r * row_stride
            b1_i = b0_i + W
            v_i = b1_i + W if has_valid else NULL
            out_row = out_0 + a * out_stride
            for j in range(j0, j1):
                if cols_p[j] == r:
                    out_row[j] = <floating>0.0
                else:
                    b0_j = cplanes_0 + j * row_stride
                    b1_j = b0_j + W
                    v_j = b1_j + W if has_valid else NULL
                    out_row[j] = <floating>_dna_pair_dist(
                        b0_i, b1_i, v_i, b0_j, b1_j, v_j,
                        W, n_sites, has_valid, metric_code, coef, gamma, nan_fill,
                    )


def dna_condensed_dm(
    const uint64_t[:, :, ::1] planes,
    bint has_valid,
    Py_ssize_t n_sites,
    floating[::1] out,
    int metric_code,
    double coef,
    double gamma,
    int num_threads,
    double nan_fill = NAN,
):
    """Compute condensed upper-triangular distance matrix (`n * (n - 1) // 2`)."""
    cdef Py_ssize_t n = planes.shape[0]
    cdef Py_ssize_t W = planes.shape[2]
    cdef Py_ssize_t row_stride = planes.shape[1] * W
    cdef Py_ssize_t n2 = 2 * n - 3
    cdef Py_ssize_t i, j, off
    if n <= 1:
        return
    cdef floating* out_p = &out[0]
    if n_sites == 0 or W == 0:
        for i in range(out.shape[0]):
            out_p[i] = <floating>nan_fill
        return

    cdef const uint64_t* planes_0 = &planes[0, 0, 0]
    cdef const uint64_t* b0_i
    cdef const uint64_t* b1_i
    cdef const uint64_t* v_i
    cdef const uint64_t* b0_j
    cdef const uint64_t* b1_j
    cdef const uint64_t* v_j
    cdef bint use_par = (num_threads > 1) and (n * n * W >= 65536) and (n >= 16)

    for i in prange(
        n - 1, nogil=True, schedule="dynamic", chunksize=8,
        num_threads=num_threads, use_threads_if=use_par,
    ):
        off = ((i * (n2 - i)) >> 1) - 1
        b0_i = planes_0 + i * row_stride
        b1_i = b0_i + W
        v_i = b1_i + W if has_valid else NULL
        for j in range(i + 1, n):
            b0_j = planes_0 + j * row_stride
            b1_j = b0_j + W
            v_j = b1_j + W if has_valid else NULL
            out_p[off + j] = <floating>_dna_pair_dist(
                b0_i, b1_i, v_i, b0_j, b1_j, v_j,
                W, n_sites, has_valid, metric_code, coef, gamma, nan_fill,
            )


# =============================================================================
# Protein / Generic 1-Byte Packing & Distance Kernels
# =============================================================================

def pack_prot_row(
    const uint8_t[::1] seq_bytes,
    const uint8_t[::1] lut,
    uint8_t[::1] row_out,
    int32_t[::1] col_valid_counts,
):
    """Recode one ASCII protein sequence via 256-byte LUT (`0`=invalid, `1..20`=AA)."""
    cdef Py_ssize_t L = seq_bytes.shape[0]
    if L == 0:
        return
    cdef Py_ssize_t s
    cdef uint8_t code
    cdef const uint8_t* sp = &seq_bytes[0]
    cdef const uint8_t* lp = &lut[0]
    cdef uint8_t* op = &row_out[0]
    cdef int32_t* cvp = &col_valid_counts[0]

    with nogil:
        for s in range(L):
            code = lp[sp[s]]
            op[s] = code
            if code != 0:
                cvp[s] += 1


def pack_prot_2d(
    const uint8_t[:, ::1] seqs,
    const uint8_t[::1] lut,
    const Py_ssize_t[::1] kept_cols,
    uint8_t[:, ::1] out,
    int num_threads,
):
    """Recode a 2D `(n, L_raw)` ASCII array into `(n, L_kept)` canonical bytes."""
    cdef Py_ssize_t n = seqs.shape[0]
    cdef Py_ssize_t L_raw = seqs.shape[1]
    cdef Py_ssize_t L = kept_cols.shape[0]
    if L == 0 or n == 0 or L_raw == 0:
        return
    cdef Py_ssize_t i, s
    cdef const uint8_t* seqs_0 = &seqs[0, 0]
    cdef const uint8_t* sp
    cdef const uint8_t* lp = &lut[0]
    cdef const Py_ssize_t* kp = &kept_cols[0]
    cdef uint8_t* out_0 = &out[0, 0]
    cdef uint8_t* op
    cdef bint use_par = (num_threads > 1) and (n * L >= 131072)

    for i in prange(n, nogil=True, num_threads=num_threads, use_threads_if=use_par):
        sp = seqs_0 + i * L_raw
        op = out_0 + i * L
        for s in range(L):
            op[s] = lp[sp[kp[s]]]


cdef inline double _prot_pair_dist(
    const uint8_t* p_i,
    const uint8_t* p_j,
    Py_ssize_t n_sites,
    bint has_valid,
    int metric_code,
    double coef,
    double gamma,
    double nan_fill,
) noexcept nogil:
    cdef Py_ssize_t s = 0, s_end, t
    cdef Py_ssize_t n_valid = 0, n_diff = 0
    cdef uint8_t ca, cb, ok, cv, cd

    if has_valid:
        # Chunked uint8 accumulation (blocks of <= 255 sites) enables compiler
        # auto-vectorization to SSE2/AVX2/AVX-512/NEON with zero overflow.
        while s < n_sites:
            s_end = s + 255
            if s_end > n_sites:
                s_end = n_sites
            cv = 0
            cd = 0
            for t in range(s, s_end):
                ca = p_i[t]
                cb = p_j[t]
                ok = (ca != 0) & (cb != 0)
                cv += ok
                cd += ok & (ca != cb)
            n_valid += cv
            n_diff += cd
            s = s_end
        return _p_to_dist(n_diff, n_valid, metric_code, coef, gamma, nan_fill)
    else:
        while s < n_sites:
            s_end = s + 255
            if s_end > n_sites:
                s_end = n_sites
            cd = 0
            for t in range(s, s_end):
                cd += (p_i[t] != p_j[t])
            n_diff += cd
            s = s_end
        return _p_to_dist(n_diff, n_sites, metric_code, coef, gamma, nan_fill)


def prot_pair_dist(
    const uint8_t[:, ::1] seqs,
    bint has_valid,
    Py_ssize_t row,
    Py_ssize_t col,
    int metric_code,
    double coef,
    double gamma,
    double nan_fill = NAN,
):
    """Compute scalar distance `d(row, col)` in O(L) time."""
    if row == col:
        return 0.0
    cdef Py_ssize_t n_sites = seqs.shape[1]
    if n_sites == 0:
        return nan_fill
    cdef const uint8_t* seqs_0 = &seqs[0, 0]
    return _prot_pair_dist(
        seqs_0 + row * n_sites,
        seqs_0 + col * n_sites,
        n_sites,
        has_valid,
        metric_code,
        coef,
        gamma,
        nan_fill,
    )


def prot_row_prefix(
    const uint8_t[:, ::1] seqs,
    bint has_valid,
    Py_ssize_t row,
    Py_ssize_t stop_col,
    floating[::1] out,
    int metric_code,
    double coef,
    double gamma,
    int num_threads,
    double nan_fill = NAN,
):
    """Compute `out[0..stop_col-1] = d(row, 0..stop_col-1)` for 1-byte sequences."""
    if stop_col <= 0:
        return
    cdef Py_ssize_t n_sites = seqs.shape[1]
    cdef floating* out_p = &out[0]
    cdef Py_ssize_t j
    if n_sites == 0:
        for j in range(stop_col):
            out_p[j] = <floating>0.0 if j == row else <floating>nan_fill
        return
    cdef const uint8_t* seqs_0 = &seqs[0, 0]
    cdef const uint8_t* p_i = seqs_0 + row * n_sites
    cdef bint use_par = (num_threads > 1) and (stop_col * n_sites >= 65536) and (stop_col >= num_threads * 4)

    for j in prange(stop_col, nogil=True, num_threads=num_threads, use_threads_if=use_par):
        if j == row:
            out_p[j] = <floating>0.0
        else:
            out_p[j] = <floating>_prot_pair_dist(
                p_i, seqs_0 + j * n_sites, n_sites, has_valid, metric_code, coef, gamma, nan_fill
            )


def prot_row_block(
    const uint8_t[:, ::1] seqs,
    bint has_valid,
    const Py_ssize_t[::1] rows,
    Py_ssize_t n_rows,
    Py_ssize_t stop_col,
    floating[:, ::1] out,
    int metric_code,
    double coef,
    double gamma,
    int num_threads,
    double nan_fill = NAN,
):
    """Compute `out[a, j] = d(rows[a], j)` for 1-byte sequences with strip tiling."""
    if n_rows <= 0 or stop_col <= 0:
        return
    cdef Py_ssize_t n_sites = seqs.shape[1]
    cdef Py_ssize_t out_stride = out.shape[1]
    cdef const Py_ssize_t* rows_p = &rows[0]
    cdef floating* out_0 = &out[0, 0]
    cdef Py_ssize_t n_strips, istrip, j0, j1, j, a, r
    cdef floating* out_row
    if n_sites == 0:
        for a in range(n_rows):
            r = rows_p[a]
            out_row = out_0 + a * out_stride
            for j in range(stop_col):
                out_row[j] = <floating>0.0 if j == r else <floating>nan_fill
        return
    cdef const uint8_t* seqs_0 = &seqs[0, 0]
    cdef const uint8_t* p_i
    cdef bint use_par

    n_strips = (stop_col + _STRIP_COLS - 1) // _STRIP_COLS
    use_par = (num_threads > 1) and (n_rows * stop_col * n_sites >= 65536) and (n_strips >= 2)

    for istrip in prange(
        n_strips, nogil=True, num_threads=num_threads, use_threads_if=use_par
    ):
        j0 = istrip * _STRIP_COLS
        j1 = j0 + _STRIP_COLS
        if j1 > stop_col:
            j1 = stop_col
        for a in range(n_rows):
            r = rows_p[a]
            p_i = seqs_0 + r * n_sites
            out_row = out_0 + a * out_stride
            for j in range(j0, j1):
                if j == r:
                    out_row[j] = <floating>0.0
                else:
                    out_row[j] = <floating>_prot_pair_dist(
                        p_i, seqs_0 + j * n_sites, n_sites, has_valid, metric_code, coef, gamma, nan_fill
                    )


def prot_cross_block(
    const uint8_t[:, ::1] row_seqs,
    const uint8_t[:, ::1] col_seqs,
    bint has_valid,
    const Py_ssize_t[::1] rows,
    const Py_ssize_t[::1] cols,
    Py_ssize_t n_rows,
    Py_ssize_t n_cols,
    floating[:, ::1] out,
    int metric_code,
    double coef,
    double gamma,
    int num_threads,
    double nan_fill = NAN,
):
    """Compute `out[a, j] = d(row_seqs[rows[a]], col_seqs[j])` with zero copy of rows."""
    if n_rows <= 0 or n_cols <= 0:
        return
    cdef Py_ssize_t n_sites = row_seqs.shape[1]
    cdef Py_ssize_t out_stride = out.shape[1]
    cdef const Py_ssize_t* rows_p = &rows[0]
    cdef const Py_ssize_t* cols_p = &cols[0]
    cdef floating* out_0 = &out[0, 0]
    cdef Py_ssize_t n_strips, istrip, j0, j1, j, a, r
    cdef floating* out_row
    if n_sites == 0:
        for a in range(n_rows):
            r = rows_p[a]
            out_row = out_0 + a * out_stride
            for j in range(n_cols):
                out_row[j] = <floating>0.0 if cols_p[j] == r else <floating>nan_fill
        return
    cdef const uint8_t* rseqs_0 = &row_seqs[0, 0]
    cdef const uint8_t* cseqs_0 = &col_seqs[0, 0]
    cdef const uint8_t* p_i
    cdef bint use_par

    n_strips = (n_cols + _STRIP_COLS - 1) // _STRIP_COLS
    use_par = (num_threads > 1) and (n_rows * n_cols * n_sites >= 65536) and (n_strips >= 2)

    for istrip in prange(
        n_strips, nogil=True, num_threads=num_threads, use_threads_if=use_par
    ):
        j0 = istrip * _STRIP_COLS
        j1 = j0 + _STRIP_COLS
        if j1 > n_cols:
            j1 = n_cols
        for a in range(n_rows):
            r = rows_p[a]
            p_i = rseqs_0 + r * n_sites
            out_row = out_0 + a * out_stride
            for j in range(j0, j1):
                if cols_p[j] == r:
                    out_row[j] = <floating>0.0
                else:
                    out_row[j] = <floating>_prot_pair_dist(
                        p_i, cseqs_0 + j * n_sites, n_sites, has_valid, metric_code, coef, gamma, nan_fill
                    )


def prot_condensed_dm(
    const uint8_t[:, ::1] seqs,
    bint has_valid,
    floating[::1] out,
    int metric_code,
    double coef,
    double gamma,
    int num_threads,
    double nan_fill = NAN,
):
    """Compute condensed upper-triangular distance matrix for 1-byte sequences."""
    cdef Py_ssize_t n = seqs.shape[0]
    if n <= 1:
        return
    cdef Py_ssize_t n_sites = seqs.shape[1]
    cdef Py_ssize_t n2 = 2 * n - 3
    cdef floating* out_p = &out[0]
    cdef Py_ssize_t i, j, off
    if n_sites == 0:
        for i in range(out.shape[0]):
            out_p[i] = <floating>nan_fill
        return
    cdef const uint8_t* seqs_0 = &seqs[0, 0]
    cdef const uint8_t* p_i
    cdef bint use_par = (num_threads > 1) and (n * n * n_sites >= 262144) and (n >= 16)

    for i in prange(
        n - 1, nogil=True, schedule="dynamic", chunksize=8,
        num_threads=num_threads, use_threads_if=use_par,
    ):
        off = ((i * (n2 - i)) >> 1) - 1
        p_i = seqs_0 + i * n_sites
        for j in range(i + 1, n):
            out_p[off + j] = <floating>_prot_pair_dist(
                p_i, seqs_0 + j * n_sites, n_sites, has_valid, metric_code, coef, gamma, nan_fill
            )


# =============================================================================
# Condensed 1D Matrix Kernels (upper & lower triangular, zero densification)
# =============================================================================

def condensed_row_prefix(
    const floating[::1] data,
    Py_ssize_t n,
    bint is_lower,
    Py_ssize_t row,
    Py_ssize_t stop_col,
    floating[::1] out,
    int num_threads,
):
    """Extract `out[0..stop_col-1] = dm[row, 0..stop_col-1]` from condensed 1D `data`."""
    if stop_col <= 0:
        return
    cdef const floating* dp = &data[0] if data.shape[0] > 0 else NULL
    cdef floating* op = &out[0]
    cdef Py_ssize_t n2 = 2 * n - 3
    cdef Py_ssize_t j, off, left_lim
    cdef bint use_par = (num_threads > 1) and (stop_col >= 8192)

    if is_lower:
        # Lower-triangular row `r` holds cols `0..r-1` contiguously at r*(r-1)//2
        left_lim = row if row < stop_col else stop_col
        if left_lim > 0:
            off = (row * (row - 1)) >> 1
            memcpy(op, dp + off, <size_t>(left_lim * sizeof(floating)))
        if row < stop_col:
            op[row] = <floating>0.0
            for j in prange(
                row + 1, stop_col, nogil=True,
                num_threads=num_threads, use_threads_if=use_par,
            ):
                op[j] = dp[((j * (j - 1)) >> 1) + row]
    else:
        # Upper-triangular row `r` holds cols `r+1..n-1` contiguously at ((r*(2n-3-r))>>1)-1 + c
        left_lim = row if row < stop_col else stop_col
        for j in prange(
            left_lim, nogil=True, num_threads=num_threads, use_threads_if=use_par
        ):
            op[j] = dp[(((j * (n2 - j)) >> 1) - 1) + row]
        if row < stop_col:
            op[row] = <floating>0.0
            if row + 1 < stop_col:
                off = ((row * (n2 - row)) >> 1) + row
                memcpy(
                    op + row + 1,
                    dp + off,
                    <size_t>((stop_col - row - 1) * sizeof(floating)),
                )


def condensed_row_block(
    const floating[::1] data,
    Py_ssize_t n,
    bint is_lower,
    const Py_ssize_t[::1] rows,
    Py_ssize_t n_rows,
    Py_ssize_t stop_col,
    floating[:, ::1] out,
    int num_threads,
):
    """Extract `out[a, 0..stop_col-1] = dm[rows[a], 0..stop_col-1]` from condensed `data`."""
    if n_rows <= 0 or stop_col <= 0:
        return
    cdef const floating* dp = &data[0] if data.shape[0] > 0 else NULL
    cdef floating* out_0 = &out[0, 0]
    cdef const Py_ssize_t* rows_p = &rows[0]
    cdef Py_ssize_t out_stride = out.shape[1]
    cdef Py_ssize_t n2 = 2 * n - 3
    cdef Py_ssize_t a, r, j, off, left_lim
    cdef floating* op
    cdef bint use_par = (num_threads > 1) and (n_rows * stop_col >= 16384) and (n_rows >= 2)

    for a in prange(n_rows, nogil=True, num_threads=num_threads, use_threads_if=use_par):
        r = rows_p[a]
        op = out_0 + a * out_stride
        left_lim = r if r < stop_col else stop_col
        if is_lower:
            if left_lim > 0:
                off = (r * (r - 1)) >> 1
                memcpy(op, dp + off, <size_t>(left_lim * sizeof(floating)))
            if r < stop_col:
                op[r] = <floating>0.0
                for j in range(r + 1, stop_col):
                    op[j] = dp[((j * (j - 1)) >> 1) + r]
        else:
            for j in range(left_lim):
                op[j] = dp[(((j * (n2 - j)) >> 1) - 1) + r]
            if r < stop_col:
                op[r] = <floating>0.0
                if r + 1 < stop_col:
                    off = ((r * (n2 - r)) >> 1) + r
                    memcpy(
                        op + r + 1,
                        dp + off,
                        <size_t>((stop_col - r - 1) * sizeof(floating)),
                    )


def condensed_to_dense(
    const floating[::1] data,
    Py_ssize_t n,
    bint is_lower,
    floating[:, ::1] out,
    int num_threads,
):
    """Unpack a 1-D condensed distance vector into a symmetric 2-D matrix.

    Allocates zero auxiliary index memory (unlike ``np.triu_indices(n, 1)``),
    using a sequential triangle copy followed by a 64x64 cache-blocked
    mirror pass.
    """
    if n <= 0:
        return
    cdef floating* out_0 = &out[0, 0]
    if n == 1:
        out_0[0] = <floating>0.0
        return
    cdef const floating* dp = &data[0]
    cdef Py_ssize_t n2 = 2 * n - 3
    cdef Py_ssize_t i, j, off, bi, bj, i0, i1, j0, j1
    cdef Py_ssize_t tile = 64
    cdef Py_ssize_t n_tiles = (n + tile - 1) // tile
    cdef bint use_par = (num_threads > 1) and (n >= 256)

    # Pass 1: copy the stored triangle sequentially + zero diagonal.
    for i in prange(n, nogil=True, num_threads=num_threads, use_threads_if=use_par):
        out_0[i * n + i] = <floating>0.0
        if is_lower:
            if i > 0:
                off = (i * (i - 1)) >> 1
                memcpy(out_0 + i * n, dp + off, <size_t>(i * sizeof(floating)))
        else:
            if i + 1 < n:
                off = ((i * (n2 - i)) >> 1) + i
                memcpy(
                    out_0 + i * n + i + 1,
                    dp + off,
                    <size_t>((n - i - 1) * sizeof(floating)),
                )

    # Pass 2: mirror the copied triangle into the opposite triangle using
    # 64x64 tiles so each thread writes strictly disjoint row stripes.
    for bi in prange(n_tiles, nogil=True, num_threads=num_threads, use_threads_if=use_par):
        i0 = bi * tile
        i1 = i0 + tile
        if i1 > n:
            i1 = n
        if is_lower:
            # Diagonal tile: mirror lower -> upper
            for i in range(i0, i1):
                for j in range(i + 1, i1):
                    out_0[i * n + j] = out_0[j * n + i]
            # Off-diagonal upper tiles: mirror from lower tiles (bj > bi)
            for bj in range(bi + 1, n_tiles):
                j0 = bj * tile
                j1 = j0 + tile
                if j1 > n:
                    j1 = n
                for i in range(i0, i1):
                    for j in range(j0, j1):
                        out_0[i * n + j] = out_0[j * n + i]
        else:
            # Diagonal tile: mirror upper -> lower
            for i in range(i0, i1):
                for j in range(i0, i):
                    out_0[i * n + j] = out_0[j * n + i]
            # Off-diagonal lower tiles: mirror from upper tiles (bj < bi)
            for bj in range(bi):
                j0 = bj * tile
                j1 = j0 + tile
                for i in range(i0, i1):
                    for j in range(j0, j1):
                        out_0[i * n + j] = out_0[j * n + i]


# =============================================================================
# Feature / Embedding Matrix Kernels (sqeuclidean, euclidean, cosine)
# =============================================================================

def feat_pair_dist(
    const floating[:, ::1] X,
    const floating[::1] norms,
    Py_ssize_t row,
    Py_ssize_t col,
    int metric_code,
):
    """Compute scalar feature distance `d(X[row], X[col])` in O(d) time."""
    if row == col:
        return 0.0
    cdef Py_ssize_t d = X.shape[1]
    if d == 0:
        return NAN if metric_code == _FEAT_COSINE else 0.0
    cdef const floating* xi = &X[row, 0]
    cdef const floating* xj = &X[col, 0]
    cdef Py_ssize_t c
    cdef double acc = 0.0, diff, val
    if metric_code == _FEAT_COSINE:
        if norms[row] == <floating>0.0 or norms[col] == <floating>0.0:
            return NAN
        for c in range(d):
            acc = acc + (<double>xi[c]) * (<double>xj[c])
        val = 1.0 - acc
        if val < 0.0:
            val = 0.0
        return val
    for c in range(d):
        diff = (<double>xi[c]) - (<double>xj[c])
        acc = acc + diff * diff
    if metric_code == _FEAT_EUCLIDEAN:
        return sqrt(acc)
    return acc


def feat_row_prefix(
    const floating[:, ::1] X,
    const floating[::1] norms,
    Py_ssize_t row,
    Py_ssize_t stop_col,
    floating[::1] out,
    int metric_code,
    int num_threads,
):
    """Compute `out[0..stop_col-1] = d(X[row], X[0..stop_col-1])` in parallel."""
    if stop_col <= 0:
        return
    cdef Py_ssize_t d = X.shape[1]
    cdef floating* op = &out[0]
    cdef Py_ssize_t j, c
    if d == 0:
        for j in range(stop_col):
            op[j] = <floating>0.0 if (j == row or metric_code != _FEAT_COSINE) else <floating>NAN
        return
    cdef const floating* X_0 = &X[0, 0]
    cdef const floating* xi = X_0 + row * d
    cdef const floating* xj
    cdef const floating* norms_p = &norms[0] if metric_code == _FEAT_COSINE else NULL
    cdef floating ni = norms_p[row] if metric_code == _FEAT_COSINE else <floating>0.0
    cdef double acc, diff, val
    cdef bint use_par = (num_threads > 1) and (stop_col * d >= 32768) and (stop_col >= num_threads * 4)

    for j in prange(stop_col, nogil=True, num_threads=num_threads, use_threads_if=use_par):
        if j == row:
            op[j] = <floating>0.0
        else:
            xj = X_0 + j * d
            if metric_code == _FEAT_COSINE:
                if ni == <floating>0.0 or norms_p[j] == <floating>0.0:
                    op[j] = <floating>NAN
                else:
                    acc = 0.0
                    for c in range(d):
                        acc = acc + (<double>xi[c]) * (<double>xj[c])
                    val = 1.0 - acc
                    if val < 0.0:
                        val = 0.0
                    op[j] = <floating>val
            else:
                acc = 0.0
                for c in range(d):
                    diff = (<double>xi[c]) - (<double>xj[c])
                    acc = acc + diff * diff
                if metric_code == _FEAT_EUCLIDEAN:
                    op[j] = <floating>sqrt(acc)
                else:
                    op[j] = <floating>acc


def feat_row_block(
    const floating[:, ::1] X,
    const floating[::1] norms,
    const Py_ssize_t[::1] rows,
    Py_ssize_t n_rows,
    Py_ssize_t stop_col,
    floating[:, ::1] out,
    int metric_code,
    int num_threads,
):
    """Compute `out[a, j] = d(X[rows[a]], X[j])` with L1-friendly strip tiling."""
    if n_rows <= 0 or stop_col <= 0:
        return
    cdef Py_ssize_t d = X.shape[1]
    cdef Py_ssize_t out_stride = out.shape[1]
    cdef const Py_ssize_t* rows_p = &rows[0]
    cdef floating* out_0 = &out[0, 0]
    cdef Py_ssize_t n_strips, istrip, j0, j1, j, a, r, c
    cdef floating* out_row
    if d == 0:
        for a in range(n_rows):
            r = rows_p[a]
            out_row = out_0 + a * out_stride
            for j in range(stop_col):
                out_row[j] = <floating>0.0 if (j == r or metric_code != _FEAT_COSINE) else <floating>NAN
        return
    cdef const floating* X_0 = &X[0, 0]
    cdef const floating* norms_p = &norms[0] if metric_code == _FEAT_COSINE else NULL
    cdef const floating* xi
    cdef const floating* xj
    cdef floating ni
    cdef double acc, diff, val
    cdef bint use_par

    n_strips = (stop_col + _STRIP_COLS - 1) // _STRIP_COLS
    use_par = (num_threads > 1) and (n_rows * stop_col * d >= 32768) and (n_strips >= 2)

    for istrip in prange(
        n_strips, nogil=True, num_threads=num_threads, use_threads_if=use_par
    ):
        j0 = istrip * _STRIP_COLS
        j1 = j0 + _STRIP_COLS
        if j1 > stop_col:
            j1 = stop_col
        for a in range(n_rows):
            r = rows_p[a]
            xi = X_0 + r * d
            ni = norms_p[r] if metric_code == _FEAT_COSINE else <floating>0.0
            out_row = out_0 + a * out_stride
            for j in range(j0, j1):
                if j == r:
                    out_row[j] = <floating>0.0
                else:
                    xj = X_0 + j * d
                    if metric_code == _FEAT_COSINE:
                        if ni == <floating>0.0 or norms_p[j] == <floating>0.0:
                            out_row[j] = <floating>NAN
                        else:
                            acc = 0.0
                            for c in range(d):
                                acc = acc + (<double>xi[c]) * (<double>xj[c])
                            val = 1.0 - acc
                            if val < 0.0:
                                val = 0.0
                            out_row[j] = <floating>val
                    else:
                        acc = 0.0
                        for c in range(d):
                            diff = (<double>xi[c]) - (<double>xj[c])
                            acc = acc + diff * diff
                        if metric_code == _FEAT_EUCLIDEAN:
                            out_row[j] = <floating>sqrt(acc)
                        else:
                            out_row[j] = <floating>acc


def feat_cross_block(
    const floating[:, ::1] row_X,
    const floating[::1] row_norms,
    const floating[:, ::1] col_X,
    const floating[::1] col_norms,
    const Py_ssize_t[::1] rows,
    const Py_ssize_t[::1] cols,
    Py_ssize_t n_rows,
    Py_ssize_t n_cols,
    floating[:, ::1] out,
    int metric_code,
    int num_threads,
):
    """Compute `out[a, j] = d(row_X[rows[a]], col_X[j])` with zero copy of rows."""
    if n_rows <= 0 or n_cols <= 0:
        return
    cdef Py_ssize_t d = row_X.shape[1]
    cdef Py_ssize_t out_stride = out.shape[1]
    cdef const Py_ssize_t* rows_p = &rows[0]
    cdef const Py_ssize_t* cols_p = &cols[0]
    cdef floating* out_0 = &out[0, 0]
    cdef Py_ssize_t n_strips, istrip, j0, j1, j, a, r, c
    cdef floating* out_row
    if d == 0:
        for a in range(n_rows):
            r = rows_p[a]
            out_row = out_0 + a * out_stride
            for j in range(n_cols):
                out_row[j] = <floating>0.0 if (cols_p[j] == r or metric_code != _FEAT_COSINE) else <floating>NAN
        return
    cdef const floating* rX_0 = &row_X[0, 0]
    cdef const floating* cX_0 = &col_X[0, 0]
    cdef const floating* rnorms_p = &row_norms[0] if metric_code == _FEAT_COSINE else NULL
    cdef const floating* cnorms_p = &col_norms[0] if metric_code == _FEAT_COSINE else NULL
    cdef const floating* xi
    cdef const floating* xj
    cdef floating ni
    cdef double acc, diff, val
    cdef bint use_par

    n_strips = (n_cols + _STRIP_COLS - 1) // _STRIP_COLS
    use_par = (num_threads > 1) and (n_rows * n_cols * d >= 32768) and (n_strips >= 2)

    for istrip in prange(
        n_strips, nogil=True, num_threads=num_threads, use_threads_if=use_par
    ):
        j0 = istrip * _STRIP_COLS
        j1 = j0 + _STRIP_COLS
        if j1 > n_cols:
            j1 = n_cols
        for a in range(n_rows):
            r = rows_p[a]
            xi = rX_0 + r * d
            ni = rnorms_p[r] if metric_code == _FEAT_COSINE else <floating>0.0
            out_row = out_0 + a * out_stride
            for j in range(j0, j1):
                if cols_p[j] == r:
                    out_row[j] = <floating>0.0
                else:
                    xj = cX_0 + j * d
                    if metric_code == _FEAT_COSINE:
                        if ni == <floating>0.0 or cnorms_p[j] == <floating>0.0:
                            out_row[j] = <floating>NAN
                        else:
                            acc = 0.0
                            for c in range(d):
                                acc = acc + (<double>xi[c]) * (<double>xj[c])
                            val = 1.0 - acc
                            if val < 0.0:
                                val = 0.0
                            out_row[j] = <floating>val
                    else:
                        acc = 0.0
                        for c in range(d):
                            diff = (<double>xi[c]) - (<double>xj[c])
                            acc = acc + diff * diff
                        if metric_code == _FEAT_EUCLIDEAN:
                            out_row[j] = <floating>sqrt(acc)
                        else:
                            out_row[j] = <floating>acc


def hash_rows_bytes(
    const uint8_t[:, ::1] data,
    uint64_t[::1] out,
    int num_threads,
):
    """Compute a 64-bit hash per row of a 2D C-contiguous ``uint8`` matrix in parallel.

    Used by :meth:`LazyDistanceMatrix.deduplicate` for :math:`O(N \\cdot L)`
    linear-time duplicate detection across DNA bit-planes, protein arrays, and
    feature matrices without allocating per-row Python ``bytes`` objects.
    """
    cdef Py_ssize_t n = data.shape[0]
    cdef Py_ssize_t n_bytes = data.shape[1]
    if n <= 0:
        return
    cdef uint64_t* out_p = &out[0]
    cdef Py_ssize_t i, b
    if n_bytes == 0:
        for i in range(n):
            out_p[i] = <uint64_t>0xCBF29CE484222325ULL
        return

    cdef const uint8_t* data_0 = &data[0, 0]
    cdef const uint8_t* row_p
    cdef Py_ssize_t n_words = n_bytes >> 3
    cdef Py_ssize_t tail_start = n_words << 3
    cdef uint64_t h, w
    cdef bint use_par = (num_threads > 1) and (n * n_bytes >= 131072)

    for i in prange(n, nogil=True, num_threads=num_threads, use_threads_if=use_par):
        row_p = data_0 + i * n_bytes
        h = <uint64_t>0xCBF29CE484222325ULL
        for b in range(n_words):
            memcpy(&w, row_p + (b << 3), 8)
            h = (h ^ w) * <uint64_t>0x9E3779B97F4A7C15ULL
            h = h ^ (h >> 30)
        for b in range(tail_start, n_bytes):
            h = (h ^ <uint64_t>row_p[b]) * <uint64_t>0x100000001B3ULL
        h = (h ^ (h >> 33)) * <uint64_t>0xFF51AFD7ED558CCDULL
        h = h ^ (h >> 33)
        out_p[i] = h
