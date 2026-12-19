"""Benchmark Phase 1: Matrix-Free `LazyDistanceMatrix` + Portable Cython `align_dists` + Delta-Free BME.

Supports both local datasets (`s105.aln`, `deblur.aln`) and `bird` datasets
(`/mnt/store3/qiyun/parame/silva/aln/` and `gtdb/`).

Examples
--------
Local validation on `s105.aln` (n = 9,232):
    python benchmarks/paper1/bench_lazy_msa.py \
        --fasta /home/drz/Dropbox/scikit-bio/align/data/s105.aln \
        --metric pdist --orders orig shuf --threads 4

Remote `bird` SILVA benchmark (routine cap: <= 16 threads, <= 20 GiB RAM):
    OMP_PLACES=cores OMP_PROC_BIND=close OMP_NUM_THREADS=16 \
    python benchmarks/paper1/bench_lazy_msa.py \
        --silva-dir /mnt/store3/qiyun/parame/silva \
        --sizes 1000 2000 5000 10000 20000 \
        --metric pdist --orders orig sorted shuf --compare-dense --threads 16
"""

from __future__ import annotations

import argparse
import gc
import resource
import time
from pathlib import Path

import numpy as np

from bmel import LazyDistanceMatrix, _bme_dfree


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _packed_mb(lazy: LazyDistanceMatrix) -> float:
    st = lazy._state
    if lazy.backend == "dna":
        return st["planes"].nbytes / (1024 * 1024)
    if lazy.backend == "protein":
        return st["seqs"].nbytes / (1024 * 1024)
    if lazy.backend == "dense":
        return st["data"].nbytes / (1024 * 1024)
    return 0.0


def _find_silva_aln(silva_dir: Path, size: int, seed: int) -> Path:
    aln_dir = silva_dir / "aln"
    for cand in [
        aln_dir / f"{size}.{seed}.aln.gz",
        aln_dir / f"{size}.{seed}.aln",
        aln_dir / f"{size}.{seed}.fna.gz",
        aln_dir / f"{size}.{seed}.fna",
        aln_dir / f"{size}.{seed}.fa.gz",
        aln_dir / f"{size}.{seed}.fa",
    ]:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not find SILVA alignment for {size}.{seed} in {aln_dir}")


def bench_fasta(
    fasta: Path,
    label: str,
    metric: str = "pdist",
    seqtype: str | None = None,
    shared_by_all: bool = False,
    dtype_name: str = "float64",
    threads: int = 16,
    orders: list[str] = ("orig",),
    compare_dense: bool = False,
    compare_skbio: bool = False,
    max_dist: float | None = None,
    seed: int = 42,
):
    dtype = np.float32 if dtype_name == "float32" else np.float64

    gc.collect()
    t0 = time.perf_counter()
    lazy_orig = LazyDistanceMatrix.from_msa(
        fasta,
        metric=metric,
        seqtype=seqtype,
        shared_by_all=shared_by_all,
        max_dist=max_dist,
        dtype=dtype,
        threads=threads,
    )
    t_load = time.perf_counter() - t0
    n = len(lazy_orig)
    n_sites = (
        lazy_orig._state["n_sites"]
        if lazy_orig.backend == "dna"
        else lazy_orig._state["seqs"].shape[1]
    )
    print(
        f"[LOAD] {label} | n={n} | kept_sites={n_sites} | backend={lazy_orig.backend} | "
        f"packed={_packed_mb(lazy_orig):.2f}MB | t_load={t_load:.3f}s | RSS={_rss_gb():.2f}GB",
        flush=True,
    )

    for ord_name in orders:
        if ord_name == "orig":
            lazy = lazy_orig
        elif ord_name == "sorted":
            idx = np.argsort(np.array(lazy_orig.ids))
            lazy = lazy_orig.reorder(idx)
        elif ord_name == "shuf":
            rng = np.random.default_rng(seed)
            idx = rng.permutation(n)
            lazy = lazy_orig.reorder(idx)
        else:
            raise ValueError(f"Unknown order {ord_name!r}")

        gc.collect()
        t0 = time.perf_counter()
        t_lz, l_lz, stats = _bme_dfree(lazy, return_stats=True, threads=threads)
        t_lazy_bme = time.perf_counter() - t0
        s_hist = stats["s_history"]
        ks = np.arange(3, n, dtype=np.float64)
        s_mean = float(s_hist.mean())
        kw_s = float(np.dot(ks, s_hist) / ks.sum())
        f_s1 = float(np.mean(s_hist == 1))
        s_max = int(s_hist.max())
        L_lz = float(l_lz.sum())
        rss_lz = _rss_gb()

        extra = ""
        if compare_dense and n <= 20000:
            gc.collect()
            t0 = time.perf_counter()
            dense_dm = lazy.to_dense(threads=threads)
            t_mat = time.perf_counter() - t0

            t0 = time.perf_counter()
            t_dn, l_dn = _bme_dfree(dense_dm, threads=threads)
            t_dn_bme = time.perf_counter() - t0
            rel_dn = float((L_lz - float(l_dn.sum())) / float(l_dn.sum()))
            extra += (
                f" | t_mat={t_mat:6.3f}s | t_dn={t_dn_bme:6.3f}s | "
                f"dL_dn={rel_dn:+.2e}"
            )

            if compare_skbio:
                from skbio.tree._me import _bme as sk_bme

                t0 = time.perf_counter()
                _, l_sk = sk_bme(dense_dm)
                t_sk = time.perf_counter() - t0
                rel_sk = float((L_lz - float(l_sk.sum())) / float(l_sk.sum()))
                extra += f" | t_sk={t_sk:6.3f}s | dL_sk={rel_sk:+.2e}"

            del dense_dm
            gc.collect()

        print(
            f"{label:14s} {ord_name:6s} | lazy_bme={t_lazy_bme:8.3f}s | "
            f"L={L_lz:10.4f} | mean(s)={s_mean:5.2f} | kw_s={kw_s:5.2f} | "
            f"f1={f_s1:.3f} | max(s)={s_max:5d} | RSS={rss_lz:.2f}GB{extra}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fasta", type=Path, default=None)
    p.add_argument("--silva-dir", type=Path, default=None)
    p.add_argument("--sizes", type=int, nargs="+", default=[1000, 2000, 5000, 10000, 20000])
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--metric", type=str, default="pdist")
    p.add_argument("--seqtype", type=str, default=None)
    p.add_argument("--shared-by-all", action="store_true")
    p.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--orders", type=str, nargs="+", default=["orig", "shuf"])
    p.add_argument("--compare-dense", action="store_true")
    p.add_argument("--compare-skbio", action="store_true")
    p.add_argument("--max-dist", type=float, default=None)
    args = p.parse_args()

    if args.fasta is not None:
        bench_fasta(
            args.fasta,
            args.fasta.stem,
            metric=args.metric,
            seqtype=args.seqtype,
            shared_by_all=args.shared_by_all,
            dtype_name=args.dtype,
            threads=args.threads,
            orders=args.orders,
            compare_dense=args.compare_dense,
            compare_skbio=args.compare_skbio,
            max_dist=args.max_dist,
        )
    elif args.silva_dir is not None:
        for sz in args.sizes:
            aln_path = _find_silva_aln(args.silva_dir, sz, args.rep)
            bench_fasta(
                aln_path,
                f"silva_{sz}",
                metric=args.metric,
                seqtype=args.seqtype or "nucl",
                shared_by_all=args.shared_by_all,
                dtype_name=args.dtype,
                threads=args.threads,
                orders=args.orders,
                compare_dense=args.compare_dense,
                compare_skbio=args.compare_skbio,
                max_dist=args.max_dist,
            )
    else:
        p.error("Provide either --fasta or --silva-dir.")


if __name__ == "__main__":
    main()
