"""Benchmark Phase 3: Delta-Free Exact BNNI, Option B (Heavy-Light Exact BSPR),
and Option A (Radius-r Bounded / Sparse Delta_R BSPR) vs. merged `skbio`.

Examples
--------
1. Dense head-to-head vs. merged `skbio` (`nni`, `spr`) on SILVA PHYLIP matrices:
    OMP_PLACES=cores OMP_PROC_BIND=close OMP_NUM_THREADS=16 \
    python benchmarks/paper1/bench_phase3.py --mode dense \
        --phylip /mnt/store3/qiyun/parame/silva/pdist/2000.0.phy.gz \
        --threads 16

2. End-to-end pipeline comparison (`bme_dfree` vs `bme_radius_r` + BNNI + BSPR):
    OMP_PLACES=cores OMP_PROC_BIND=close OMP_NUM_THREADS=16 \
    python benchmarks/paper1/bench_phase3.py --mode pipeline \
        --fasta /mnt/store3/qiyun/parame/silva/aln/5000.0.aln.gz \
        --metric pdist --max-dist 1.0 --threads 16
"""

from __future__ import annotations

import argparse
import gc
import resource
import time
from pathlib import Path

import numpy as np
from skbio import DistanceMatrix
from skbio.tree._me import _bnni as sk_bnni
from skbio.tree._me import _spr as sk_spr

from bmel import (
    LazyDistanceMatrix,
    _bme_dfree,
    _bme_radius_r,
    _bnni_dfree,
    _bspr_dfree,
)


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _unrooted_splits_128(tree: np.ndarray, m: int, h_lo: np.ndarray, h_hi: np.ndarray):
    N = tree.shape[0]
    order = np.empty(N, dtype=np.intp)
    stk = [0]
    idx = 0
    while stk:
        u = stk.pop()
        order[idx] = u
        idx += 1
        lft = int(tree[u, 0])
        if lft != 0:
            stk.append(int(tree[u, 1]))
            stk.append(lft)
    sub_lo = np.zeros(N, dtype=np.uint64)
    sub_hi = np.zeros(N, dtype=np.uint64)
    sub_cnt = np.zeros(N, dtype=np.intp)
    all_lo = np.bitwise_xor.reduce(h_lo)
    all_hi = np.bitwise_xor.reduce(h_hi)
    splits = set()
    for i in range(N - 1, 0, -1):
        u = int(order[i])
        lft = int(tree[u, 0])
        if lft == 0:
            tax = int(tree[u, 1])
            sub_lo[u] = h_lo[tax]
            sub_hi[u] = h_hi[tax]
            sub_cnt[u] = 1
        else:
            rgt = int(tree[u, 1])
            lo = sub_lo[lft] ^ sub_lo[rgt]
            hi = sub_hi[lft] ^ sub_hi[rgt]
            cnt = sub_cnt[lft] + sub_cnt[rgt]
            sub_lo[u] = lo
            sub_hi[u] = hi
            sub_cnt[u] = cnt
            if 2 <= cnt <= m - 2:
                c_lo = lo ^ all_lo
                c_hi = hi ^ all_hi
                a = (int(hi), int(lo))
                b = (int(c_hi), int(c_lo))
                splits.add(a if a < b else b)
    return splits


def fast_norm_rf(tree1: np.ndarray, tree2: np.ndarray, m: int) -> float:
    if m <= 3:
        return 0.0
    rng = np.random.default_rng(0x5EED1234)
    h_lo = rng.integers(0, 1 << 64, size=m, dtype=np.uint64)
    h_hi = rng.integers(0, 1 << 64, size=m, dtype=np.uint64)
    s1 = _unrooted_splits_128(tree1, m, h_lo, h_hi)
    s2 = _unrooted_splits_128(tree2, m, h_lo, h_hi)
    return float(len(s1 ^ s2)) / float(2 * (m - 3))


def _preorder_of(tree: np.ndarray) -> np.ndarray:
    n = tree.shape[0]
    order = np.empty(n, dtype=np.intp)
    stk = [0]
    idx = 0
    while stk:
        u = stk.pop()
        order[idx] = u
        idx += 1
        lft = int(tree[u, 0])
        if lft != 0:
            stk.append(int(tree[u, 1]))
            stk.append(lft)
    return order


def bench_dense(
    phylip_path: Path,
    threads: int = 16,
    dtype_name: str = "float64",
    run_skbio_spr: bool = True,
    run_exact_bspr: bool = True,
    max_rounds_large: int | None = None,
):
    dtype = np.float32 if dtype_name == "float32" else np.float64
    t0 = time.perf_counter()
    dm_obj = DistanceMatrix.read(
        str(phylip_path), format="phylip_dm", verify=False, layout="lower", strict=False
    )
    dm = np.ascontiguousarray(dm_obj.data, dtype=dtype)
    del dm_obj
    gc.collect()
    m = dm.shape[0]
    n = 2 * m - 3
    t_read = time.perf_counter() - t0

    t0 = time.perf_counter()
    t_bme, l_bme = _bme_dfree(dm, threads=threads)
    t_bme_dt = time.perf_counter() - t0
    L_bme = float(l_bme.sum(dtype=np.float64))
    o_bme = _preorder_of(t_bme)

    print(
        f"\n=== DENSE {phylip_path.name} (n={m}, {dtype_name}, {threads}T) ===\n"
        f"  read={t_read:.2f}s | bme_dfree={t_bme_dt:.3f}s | L_bme={L_bme:.6f} | RSS={_rss_gb():.2f}GB",
        flush=True,
    )

    # --- 1. BNNI comparison ---
    t_sk_nni = t_bme.copy()
    o_sk_nni = o_bme.copy()
    l_sk_nni = np.empty(n, dtype=dtype)
    t0 = time.perf_counter()
    sk_bnni(dm, t_sk_nni, o_sk_nni, l_sk_nni, tol=1e-7, parallel=True)
    dt_sk_nni = time.perf_counter() - t0
    L_sk_nni = float(l_sk_nni.sum(dtype=np.float64))
    print(
        f"  [BNNI] skbio._bnni         | time={dt_sk_nni:8.3f}s | L={L_sk_nni:12.6f} | "
        f"RSS={_rss_gb():.2f}GB",
        flush=True,
    )

    for batch_flag, tag in ((False, "exact (batch=F)"), (True, "batch (batch=T)")):
        tr = t_bme.copy()
        od = o_bme.copy()
        ln = np.empty(n, dtype=dtype)
        t0 = time.perf_counter()
        tr, ln, st = _bnni_dfree(
            dm, tr, order=od, lens=ln, tol=1e-7, batch=batch_flag, threads=threads, return_stats=True
        )
        dt = time.perf_counter() - t0
        L = float(st["final_L"])
        nrf = fast_norm_rf(tr, t_sk_nni, m)
        rel = (L - L_sk_nni) / L_sk_nni
        print(
            f"  [BNNI] bmel {tag:15s} | time={dt:8.3f}s ({dt_sk_nni / dt:5.2f}x) | "
            f"L={L:12.6f} | dL/L={rel:+.2e} | nRF={nrf:.4f} | "
            f"swaps={st['n_swaps']:5d} | rnds={st['n_rounds']:4d}",
            flush=True,
        )
        if batch_flag:
            t_after_bnni = tr.copy()
            o_after_bnni = _preorder_of(tr)

    # --- 2. BSPR comparison (starting from BME tree AND from BNNI tree) ---
    t_ref_spr = None
    L_ref_spr = None
    dt_sk_spr = None

    if run_skbio_spr and m <= 5000:
        t_sk_s = t_bme.copy()
        o_sk_s = o_bme.copy()
        l_sk_s = np.empty(n, dtype=dtype)
        t0 = time.perf_counter()
        sk_spr(dm, t_sk_s, o_sk_s, l_sk_s, balanced=True, tol=1e-7, parallel=True)
        dt_sk_spr = time.perf_counter() - t0
        L_ref_spr = float(l_sk_s.sum(dtype=np.float64))
        t_ref_spr = t_sk_s
        print(
            f"  [BSPR from BME]  skbio._spr          | time={dt_sk_spr:8.3f}s | L={L_ref_spr:12.6f} | "
            f"RSS={_rss_gb():.2f}GB",
            flush=True,
        )

    configs = []
    if run_exact_bspr and m <= 5000:
        configs.append(("BME", t_bme, o_bme, None, False, "OptB Exact (batch=F)"))
    configs.extend([
        ("BME", t_bme, o_bme, None, True, "OptB Batch (batch=T)"),
        ("BME", t_bme, o_bme, 8, True, "OptA r=8   (batch=T)"),
        ("BME", t_bme, o_bme, 10, True, "OptA r=10  (batch=T)"),
        ("BNNI", t_after_bnni, o_after_bnni, None, True, "OptB Batch (batch=T)"),
        ("BNNI", t_after_bnni, o_after_bnni, 8, True, "OptA r=8   (batch=T)"),
        ("BNNI", t_after_bnni, o_after_bnni, 10, True, "OptA r=10  (batch=T)"),
    ])

    for src_name, tr0, od0, r_cap, batch_flag, label in configs:
        tr = tr0.copy()
        od = od0.copy()
        ln = np.empty(n, dtype=dtype)
        t0 = time.perf_counter()
        tr, ln, st = _bspr_dfree(
            dm,
            tr,
            order=od,
            lens=ln,
            max_dist=r_cap,
            tol=1e-7,
            batch=batch_flag,
            threads=threads,
            max_rounds=max_rounds_large,
            return_stats=True,
        )
        dt = time.perf_counter() - t0
        L = float(st["final_L"])
        if L_ref_spr is not None and t_ref_spr is not None:
            rel = (L - L_ref_spr) / L_ref_spr
            nrf = fast_norm_rf(tr, t_ref_spr, m)
            spd = f"({dt_sk_spr / dt:6.2f}x)" if dt_sk_spr is not None else ""
            cmp_str = f"dL/L={rel:+.2e} | nRF={nrf:.4f}"
        else:
            spd = ""
            cmp_str = f"dL_vs_bme={(L - L_bme) / L_bme:+.2e}"
        print(
            f"  [BSPR from {src_name:4s}] {label:20s} | time={dt:8.3f}s {spd:9s} | "
            f"L={L:12.6f} | {cmp_str} | moves={st['n_moves']:5d} | rnds={st['n_rounds']:4d}",
            flush=True,
        )


def bench_pipeline(
    fasta: Path,
    metric: str = "pdist",
    seqtype: str | None = None,
    max_dist_metric: float | None = None,
    threads: int = 16,
    radii_build: list[int] = (10, 12),
    bspr_r: int = 8,
    use_dense_refine: bool = True,
):
    """Compare end-to-end exact BME vs Radius-R BME before & after BNNI + BSPR."""
    t0 = time.perf_counter()
    lazy = LazyDistanceMatrix.from_msa(
        fasta, metric=metric, seqtype=seqtype, max_dist=max_dist_metric, threads=threads
    )
    t_load = time.perf_counter() - t0
    m = len(lazy)
    print(
        f"\n=== PIPELINE {fasta.name} (n={m}, metric={metric}, {threads}T, t_load={t_load:.2f}s) ===",
        flush=True,
    )

    dm_ref = lazy.to_dense(threads=threads) if (use_dense_refine and m <= 20000) else lazy

    # Pipeline 1: Exact BME -> BNNI(batch=T) -> BSPR(r, batch=T)
    t0 = time.perf_counter()
    t_ex, l_ex = _bme_dfree(lazy, threads=threads)
    dt_ex = time.perf_counter() - t0
    L_ex0 = float(l_ex.sum(dtype=np.float64))

    t_ex_n = t_ex.copy()
    t0 = time.perf_counter()
    t_ex_n, _, st_en = _bnni_dfree(dm_ref, t_ex_n, batch=True, threads=threads, return_stats=True)
    dt_en = time.perf_counter() - t0

    t_ex_s = t_ex_n.copy()
    t0 = time.perf_counter()
    t_ex_s, _, st_es = _bspr_dfree(
        dm_ref, t_ex_s, max_dist=bspr_r, batch=True, threads=threads, return_stats=True
    )
    dt_es = time.perf_counter() - t0

    print(
        f"  Exact BME        | build={dt_ex:7.2f}s L={L_ex0:10.4f} | "
        f"+BNNI={dt_en:6.2f}s L={st_en['final_L']:10.4f} ({st_en['n_swaps']} sw) | "
        f"+BSPR(r={bspr_r})={dt_es:6.2f}s L={st_es['final_L']:10.4f} ({st_es['n_moves']} mv, {st_es['n_rounds']} rd) | "
        f"RSS={_rss_gb():.2f}GB",
        flush=True,
    )

    for R in radii_build:
        t0 = time.perf_counter()
        t_r, l_r = _bme_radius_r(lazy, radius=R, threads=threads)
        dt_r = time.perf_counter() - t0
        L_r0 = float(l_r.sum(dtype=np.float64))
        nrf0 = fast_norm_rf(t_r, t_ex, m)

        t_rn = t_r.copy()
        t0 = time.perf_counter()
        t_rn, _, st_rn = _bnni_dfree(dm_ref, t_rn, batch=True, threads=threads, return_stats=True)
        dt_rn = time.perf_counter() - t0
        nrf_n = fast_norm_rf(t_rn, t_ex_n, m)

        t_rs = t_rn.copy()
        t0 = time.perf_counter()
        t_rs, _, st_rs = _bspr_dfree(
            dm_ref, t_rs, max_dist=bspr_r, batch=True, threads=threads, return_stats=True
        )
        dt_rs = time.perf_counter() - t0
        nrf_s = fast_norm_rf(t_rs, t_ex_s, m)

        dL_s = (st_rs["final_L"] - st_es["final_L"]) / st_es["final_L"]
        print(
            f"  Radius R={R:2d} BME  | build={dt_r:7.2f}s L={L_r0:10.4f} (nRF={nrf0:.4f}) | "
            f"+BNNI={dt_rn:6.2f}s L={st_rn['final_L']:10.4f} (nRF={nrf_n:.4f}) | "
            f"+BSPR(r={bspr_r})={dt_rs:6.2f}s L={st_rs['final_L']:10.4f} (dL/L={dL_s:+.2e}, nRF={nrf_s:.4f})",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["dense", "pipeline", "isolated_rss"], required=True)
    p.add_argument("--phylip", type=Path, default=None)
    p.add_argument("--fasta", type=Path, default=None)
    p.add_argument("--metric", type=str, default="pdist")
    p.add_argument("--seqtype", type=str, default=None)
    p.add_argument("--max-dist", type=float, default=None)
    p.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--skip-skbio-spr", action="store_true")
    p.add_argument("--skip-exact-bspr", action="store_true")
    p.add_argument("--max-rounds", type=int, default=None)
    p.add_argument("--bspr-r", type=int, default=8)
    p.add_argument("--radii", type=int, nargs="+", default=[10, 12])
    p.add_argument("--lazy-refine", action="store_true")
    args = p.parse_args()

    if args.mode == "dense":
        bench_dense(
            args.phylip,
            threads=args.threads,
            dtype_name=args.dtype,
            run_skbio_spr=not args.skip_skbio_spr,
            run_exact_bspr=not args.skip_exact_bspr,
            max_rounds_large=args.max_rounds,
        )
    elif args.mode == "pipeline":
        bench_pipeline(
            args.fasta,
            metric=args.metric,
            seqtype=args.seqtype,
            max_dist_metric=args.max_dist,
            threads=args.threads,
            radii_build=args.radii,
            bspr_r=args.bspr_r,
            use_dense_refine=not args.lazy_refine,
        )
    elif args.mode == "isolated_rss":
        # Measure isolated Peak RSS of bmel BNNI + BSPR without skbio's adm
        dtype = np.float32 if args.dtype == "float32" else np.float64
        dm_obj = DistanceMatrix.read(
            str(args.phylip), format="phylip_dm", verify=False, layout="lower", strict=False
        )
        dm = np.ascontiguousarray(dm_obj.data, dtype=dtype)
        del dm_obj
        gc.collect()
        m = dm.shape[0]
        t_bme, _ = _bme_dfree(dm, threads=args.threads)
        rss_bme = _rss_gb()
        t0 = time.perf_counter()
        t_n, _, st_n = _bnni_dfree(dm, t_bme.copy(), batch=True, threads=args.threads, return_stats=True)
        dt_n = time.perf_counter() - t0
        rss_n = _rss_gb()
        t0 = time.perf_counter()
        t_s, _, st_s = _bspr_dfree(
            dm, t_n.copy(), max_dist=args.bspr_r if args.bspr_r > 0 else None,
            batch=True, threads=args.threads, max_rounds=args.max_rounds, return_stats=True,
        )
        dt_s = time.perf_counter() - t0
        rss_s = _rss_gb()
        print(
            f"[ISOLATED RSS] {args.phylip.name} (n={m}, {args.dtype}, {args.threads}T, r={args.bspr_r}):\n"
            f"  RSS after BME={rss_bme:.2f}GB | BNNI(batch)={dt_n:.2f}s L={st_n['final_L']:.4f} RSS={rss_n:.2f}GB | "
            f"BSPR(batch)={dt_s:.2f}s ({st_s['n_moves']} mv, {st_s['n_rounds']} rd) L={st_s['final_L']:.4f} RSS={rss_s:.2f}GB",
            flush=True,
        )


if __name__ == "__main__":
    main()
