"""Benchmark Phase 2: Radius-R Sparse Delta_R Single-Pass Streaming BME.

Compares Plan 1 (Delta-Free Exact BME) against Phase 2 (Radius-R Sparse Delta_R)
across MSA inputs (`--fasta` / `--silva-dir`) and streaming PHYLIP distance
matrices (`--phylip` / `--silva-pdist-dir`).

Examples
--------
Remote `bird` SILVA MSA sweep (routine cap: <= 16 threads, <= 20 GiB RAM):
    OMP_PLACES=cores OMP_PROC_BIND=close OMP_NUM_THREADS=16 \
    python benchmarks/paper1/bench_radius_r.py \
        --silva-dir /mnt/store3/qiyun/parame/silva \
        --sizes 1000 5000 10000 20000 --radii 6 8 10 12 \
        --metric pdist --max-dist 1.0 --threads 16

Remote `bird` streaming PHYLIP benchmark:
    OMP_PLACES=cores OMP_PROC_BIND=close OMP_NUM_THREADS=16 \
    python benchmarks/paper1/bench_radius_r.py \
        --phylip /mnt/store3/qiyun/parame/silva/pdist/20000.0.phy.gz \
        --radii 8 10 12 --threads 16
"""

from __future__ import annotations

import argparse
import gc
import resource
import time
from pathlib import Path

import numpy as np

from bmel import LazyDistanceMatrix, _bme_dfree, _bme_radius_r


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _unrooted_splits_128(tree: np.ndarray, m: int, h_lo: np.ndarray, h_hi: np.ndarray) -> set[tuple[int, int]]:
    """Compute exact 128-bit XOR hashes of all m - 3 nontrivial unrooted splits in O(n)."""
    N = tree.shape[0]
    # Build preorder iteratively from root 0
    order = np.empty(N, dtype=np.intp)
    stack = [0]
    idx = 0
    while stack:
        u = stack.pop()
        order[idx] = u
        idx += 1
        left = int(tree[u, 0])
        if left != 0:
            stack.append(int(tree[u, 1]))
            stack.append(left)

    sub_lo = np.zeros(N, dtype=np.uint64)
    sub_hi = np.zeros(N, dtype=np.uint64)
    sub_cnt = np.zeros(N, dtype=np.intp)

    all_lo = np.bitwise_xor.reduce(h_lo)
    all_hi = np.bitwise_xor.reduce(h_hi)

    splits: set[tuple[int, int]] = set()
    for i in range(N - 1, 0, -1):
        u = int(order[i])
        left = int(tree[u, 0])
        if left == 0:
            tax = int(tree[u, 1])
            sub_lo[u] = h_lo[tax]
            sub_hi[u] = h_hi[tax]
            sub_cnt[u] = 1
        else:
            right = int(tree[u, 1])
            lo = sub_lo[left] ^ sub_lo[right]
            hi = sub_hi[left] ^ sub_hi[right]
            cnt = sub_cnt[left] + sub_cnt[right]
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
    """Normalized unrooted Robinson-Foulds distance in [0, 1] via 128-bit split hashes."""
    if m <= 3:
        return 0.0
    rng = np.random.default_rng(0x5EED1234)
    h_lo = rng.integers(0, 1 << 64, size=m, dtype=np.uint64)
    h_hi = rng.integers(0, 1 << 64, size=m, dtype=np.uint64)
    s1 = _unrooted_splits_128(tree1, m, h_lo, h_hi)
    s2 = _unrooted_splits_128(tree2, m, h_lo, h_hi)
    return float(len(s1 ^ s2)) / float(2 * (m - 3))


def _find_silva_aln(silva_dir: Path, size: int, seed: int) -> Path:
    aln_dir = silva_dir / "aln"
    for cand in [
        aln_dir / f"{size}.{seed}.aln.gz",
        aln_dir / f"{size}.{seed}.aln",
        aln_dir / f"{size}.{seed}.fna.gz",
    ]:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not find SILVA alignment for {size}.{seed} in {aln_dir}")


def bench_msa(
    fasta: Path,
    label: str,
    radii: list[int],
    metric: str = "pdist",
    seqtype: str | None = None,
    max_dist: float | None = None,
    dtype_name: str = "float64",
    threads: int = 16,
    skip_exact: bool = False,
):
    dtype = np.float32 if dtype_name == "float32" else np.float64
    gc.collect()
    t0 = time.perf_counter()
    lazy = LazyDistanceMatrix.from_msa(
        fasta,
        metric=metric,
        seqtype=seqtype,
        max_dist=max_dist,
        dtype=dtype,
        threads=threads,
    )
    t_load = time.perf_counter() - t0
    m = len(lazy)
    print(
        f"\n[MSA] {label} | n={m} | metric={metric} | max_dist={max_dist} | "
        f"t_load={t_load:.3f}s | RSS={_rss_gb():.2f}GB",
        flush=True,
    )

    t_ex = None
    L_ex = None
    t_dfree = None
    if not skip_exact:
        gc.collect()
        t0 = time.perf_counter()
        t_ex, l_ex = _bme_dfree(lazy, threads=threads)
        t_dfree = time.perf_counter() - t0
        L_ex = float(l_ex.sum())
        print(
            f"  Plan1 dfree  | time={t_dfree:8.3f}s | speedup=  1.00x | "
            f"L={L_ex:12.4f} | dL/L=+0.00e+00 | nRF=0.0000 | RSS={_rss_gb():.2f}GB",
            flush=True,
        )

    for R in radii:
        gc.collect()
        t0 = time.perf_counter()
        t_r, l_r, st = _bme_radius_r(lazy, radius=R, threads=threads, return_stats=True)
        dt = time.perf_counter() - t0
        L_r = float(l_r.sum())
        if L_ex is not None and t_ex is not None:
            rel_dl = (L_r - L_ex) / L_ex
            nrf = fast_norm_rf(t_ex, t_r, m)
            spd = f"{t_dfree / dt:6.2f}x"
            acc_str = f"dL/L={rel_dl:+.2e} | nRF={nrf:.4f}"
        else:
            spd = "    n/a"
            acc_str = "dL/L=     n/a | nRF=   n/a"
        print(
            f"  Radius R={R:2d}  | time={dt:8.3f}s | speedup={spd} | "
            f"L={L_r:12.4f} | {acc_str} | ent/tax={st['entries_per_taxon']:5.1f} | "
            f"ht={st['ht_mb']:6.1f}MB | rehash={st['rehashes']:2d} | RSS={_rss_gb():.2f}GB",
            flush=True,
        )


def bench_phylip(
    phylip_path: Path,
    radii: list[int],
    dtype_name: str = "float64",
    threads: int = 16,
    compare_exact: bool = False,
):
    dtype = np.float32 if dtype_name == "float32" else np.float64
    print(f"\n[PHYLIP STREAM] {phylip_path.name} | dtype={dtype_name} | threads={threads}", flush=True)

    t_ex = None
    L_ex = None
    m_ex = None
    if compare_exact:
        from skbio import DistanceMatrix

        t0 = time.perf_counter()
        dm_obj = DistanceMatrix.read(
            str(phylip_path), format="phylip_dm", verify=False, layout="lower", strict=False
        )
        t_read = time.perf_counter() - t0
        dm_arr = dm_obj.data.astype(dtype, copy=False)
        m_ex = dm_arr.shape[0]
        t0 = time.perf_counter()
        t_ex, l_ex = _bme_dfree(dm_arr, threads=threads)
        t_df = time.perf_counter() - t0
        L_ex = float(l_ex.sum())
        print(
            f"  Dense read+dfree | read={t_read:7.3f}s | dfree={t_df:7.3f}s | "
            f"total={t_read + t_df:8.3f}s | L={L_ex:12.4f} | RSS={_rss_gb():.2f}GB",
            flush=True,
        )
        del dm_obj, dm_arr
        gc.collect()

    for R in radii:
        gc.collect()
        t0 = time.perf_counter()
        t_r, l_r, st = _bme_radius_r(
            phylip_path, radius=R, threads=threads, dtype=dtype, return_stats=True
        )
        dt = time.perf_counter() - t0
        L_r = float(l_r.sum())
        m = (t_r.shape[0] + 3) // 2
        if L_ex is not None and t_ex is not None and m_ex == m:
            rel_dl = (L_r - L_ex) / L_ex
            nrf = fast_norm_rf(t_ex, t_r, m)
            acc_str = f"dL/L={rel_dl:+.2e} | nRF={nrf:.4f}"
        else:
            acc_str = ""
        print(
            f"  Stream R={R:2d}  | n={m:6d} | time={dt:8.3f}s | L={L_r:12.4f} | "
            f"{acc_str}{' | ' if acc_str else ''}ent/tax={st['entries_per_taxon']:5.1f} | "
            f"ht={st['ht_mb']:6.1f}MB | rehash={st['rehashes']:2d} | RSS={_rss_gb():.2f}GB",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fasta", type=Path, default=None)
    p.add_argument("--silva-dir", type=Path, default=None)
    p.add_argument("--phylip", type=Path, default=None)
    p.add_argument("--sizes", type=int, nargs="+", default=[1000, 5000, 10000, 20000])
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--radii", type=int, nargs="+", default=[6, 8, 10, 12])
    p.add_argument("--metric", type=str, default="pdist")
    p.add_argument("--seqtype", type=str, default=None)
    p.add_argument("--max-dist", type=float, default=None)
    p.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--skip-exact", action="store_true")
    p.add_argument("--compare-exact", action="store_true")
    args = p.parse_args()

    if args.phylip is not None:
        bench_phylip(
            args.phylip,
            radii=args.radii,
            dtype_name=args.dtype,
            threads=args.threads,
            compare_exact=args.compare_exact,
        )
    elif args.fasta is not None:
        bench_msa(
            args.fasta,
            args.fasta.stem,
            radii=args.radii,
            metric=args.metric,
            seqtype=args.seqtype,
            max_dist=args.max_dist,
            dtype_name=args.dtype,
            threads=args.threads,
            skip_exact=args.skip_exact,
        )
    elif args.silva_dir is not None:
        for sz in args.sizes:
            aln_path = _find_silva_aln(args.silva_dir, sz, args.rep)
            bench_msa(
                aln_path,
                f"silva_{sz}",
                radii=args.radii,
                metric=args.metric,
                seqtype=args.seqtype or "nucl",
                max_dist=args.max_dist,
                dtype_name=args.dtype,
                threads=args.threads,
                skip_exact=args.skip_exact,
            )
    else:
        p.error("Provide --fasta, --silva-dir, or --phylip.")


if __name__ == "__main__":
    main()
