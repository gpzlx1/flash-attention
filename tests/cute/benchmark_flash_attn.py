#!/usr/bin/env python3
"""Benchmark for FlashAttention-4 (CuTe DSL) forward and backward passes.

Sweeps over sequence lengths, head dimensions, causal/non-causal, MHA/GQA/MQA,
dtypes, and optionally compares against cuDNN SDPA.

Usage examples:
    # Basic sweep (forward only, default configs)
    python tests/cute/benchmark_flash_attn.py

    # Forward + backward
    python tests/cute/benchmark_flash_attn.py --bwd

    # Specific head dims and sequence lengths
    python tests/cute/benchmark_flash_attn.py --headdim 64,128,192-128 --seqlen 1k,4k,8k,16k

    # GQA with ratio 4
    python tests/cute/benchmark_flash_attn.py --gqa-ratio 4

    # Compare with cuDNN
    python tests/cute/benchmark_flash_attn.py --cudnn

    # Causal only, bf16, with backward
    python tests/cute/benchmark_flash_attn.py --causal true --bwd --dtype bf16

    # Varlen benchmark
    python tests/cute/benchmark_flash_attn.py --varlen --seqlen 2k,4k,8k
"""

import argparse
import time
from typing import List, Optional, Tuple

import torch
from einops import rearrange

from flash_attn.cute.interface import flash_attn_func, flash_attn_varlen_func


try:
    from triton.testing import do_bench
except ImportError:
    do_bench = None


# ── FLOPs calculation ────────────────────────────────────────────────────────


def flops(batch, nheads, seqlen_q, seqlen_k, headdim, headdim_v, causal=False, window_size=(None, None)):
    """Compute attention FLOPs (2 * Q*K + 2 * attn*V per cell, adjusted for masking)."""
    if causal:
        avg_seqlen = (max(0, seqlen_k - seqlen_q) + seqlen_k) / 2
    elif window_size == (None, None):
        avg_seqlen = seqlen_k
    else:
        row_idx = torch.arange(seqlen_q, device="cuda")
        col_left = (
            torch.maximum(row_idx + seqlen_k - seqlen_q - window_size[0], torch.tensor(0))
            if window_size[0] is not None
            else torch.zeros_like(row_idx)
        )
        col_right = (
            torch.minimum(row_idx + seqlen_k - seqlen_q + window_size[1], torch.tensor(seqlen_k - 1))
            if window_size[1] is not None
            else torch.full_like(row_idx, seqlen_k - 1)
        )
        avg_seqlen = (col_right - col_left + 1).float().mean().item()
    return batch * nheads * 2 * seqlen_q * avg_seqlen * (headdim + headdim_v)


# ── Timing helpers ───────────────────────────────────────────────────────────


def _time_cuda_events(fn, warmup=5, rep=20):
    """Time a zero-arg callable using CUDA events. Returns median time in seconds."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(rep):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e-3)

    times.sort()
    return times[len(times) // 2]


def time_fn(fn, warmup=5, rep=20):
    """Time a zero-arg callable. Uses triton do_bench if available, else CUDA events."""
    if do_bench is not None:
        return do_bench(fn, warmup=warmup, rep=rep) * 1e-3
    return _time_cuda_events(fn, warmup=warmup, rep=rep)


# ── Argument parsing ─────────────────────────────────────────────────────────


def parse_int_k(s):
    s = s.strip().lower()
    if s.endswith("k"):
        return int(s[:-1]) * 1024
    return int(s)


def csv_ints(s):
    return [parse_int_k(x) for x in s.split(",")]


def parse_headdims(s):
    """Parse 'hdim' or 'hdim_qk-hdim_v', comma-separated.

    Examples: '128' -> [(128,128)], '192-128' -> [(192,128)], '64,128' -> [(64,64),(128,128)]
    """
    result = []
    for item in s.split(","):
        if "-" in item:
            parts = item.split("-")
            result.append((int(parts[0]), int(parts[1])))
        else:
            d = int(item)
            result.append((d, d))
    return result


DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def parse_args():
    p = argparse.ArgumentParser(
        description="Benchmark FlashAttention-4 (CuTe DSL)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument(
        "--seqlen", type=csv_ints, default=[512, 1024, 2048, 4096, 8192],
        help="Sequence length(s), comma-separated. Supports k suffix, e.g. 1k,2k,8k",
    )
    p.add_argument(
        "--headdim", type=parse_headdims, default=[(128, 128)],
        help="Head dim(s), comma-separated. Each is hdim or hdim_qk-hdim_v. E.g. 64,128,192-128",
    )
    p.add_argument(
        "--dtype", type=str, default="bf16", choices=list(DTYPE_MAP.keys()),
        help="Data type (default: bf16)",
    )
    p.add_argument("--batch-size", type=int, default=None, help="Batch size (default: auto)")
    p.add_argument(
        "--total-tokens", type=parse_int_k, default="32k",
        help="Total tokens for auto batch size (default: 32k)",
    )
    p.add_argument(
        "--nheads", type=int, default=None,
        help="Number of Q heads (default: auto based on headdim)",
    )
    p.add_argument("--nheads-kv", type=int, default=None, help="Number of KV heads (default: nheads)")
    p.add_argument("--gqa-ratio", type=int, default=None, help="GQA ratio: nheads // nheads_kv")
    p.add_argument(
        "--causal", type=str.lower, default="both", choices=["true", "false", "both"],
        help="Causal mode (default: both)",
    )
    p.add_argument("--bwd", action="store_true", help="Also benchmark backward pass")
    p.add_argument("--fwd-only", action="store_true", help="Only benchmark forward pass (no backward even with --bwd)")
    p.add_argument("--bwd-only", action="store_true", help="Only benchmark backward pass")
    p.add_argument("--deterministic", action="store_true", default=False)
    p.add_argument("--softcap", type=float, default=0.0, help="Softcap value (default: 0.0)")
    p.add_argument(
        "--window-left", type=int, default=None,
        help="Left sliding window size (enables local attention)",
    )
    p.add_argument("--window-right", type=int, default=None, help="Right sliding window size")
    p.add_argument("--varlen", action="store_true", help="Use variable-length sequences")
    p.add_argument("--cudnn", action="store_true", help="Also benchmark cuDNN SDPA for comparison")
    p.add_argument("--warmup", type=int, default=100, help="Warmup iterations")
    p.add_argument("--rep", type=int, default=500, help="Benchmark repetitions")
    p.add_argument("--csv", type=str, default=None, help="Output CSV file path")

    return p.parse_args()


# ── Benchmark logic ──────────────────────────────────────────────────────────


def _make_bwd_fn(fwd_fn, g, inputs):
    """Create a backward-pass closure from a forward function."""
    out = fwd_fn()
    if isinstance(out, tuple):
        out = out[0]
    g_match = g[: out.shape[0]] if g.shape[0] != out.shape[0] else g

    def bwd():
        for x in inputs:
            x.grad = None
        out.backward(g_match, retain_graph=True)

    return bwd


def _get_gpu_name():
    return torch.cuda.get_device_name(0).replace("NVIDIA ", "").replace("GeForce ", "")


def _auto_nheads(headdim):
    if headdim <= 64:
        return 32
    if headdim <= 128:
        return 16
    if headdim <= 192:
        return 16
    return 8


def benchmark_config(
    seqlen: int,
    headdim: int,
    headdim_v: int,
    nheads: int,
    nheads_kv: int,
    batch_size: int,
    dtype: torch.dtype,
    causal: bool,
    window_size: Tuple[Optional[int], Optional[int]],
    softcap: float,
    deterministic: bool,
    varlen: bool,
    warmup: int,
    rep: int,
    do_backward: bool,
    do_forward: bool,
    do_cudnn: bool,
):
    """Benchmark a single configuration. Returns dict of results."""
    device = "cuda"
    results = {}

    has_backward = do_backward
    q = torch.randn(
        batch_size, seqlen, nheads, headdim,
        device=device, dtype=dtype, requires_grad=has_backward,
    )
    k = torch.randn(
        batch_size, seqlen, nheads_kv, headdim,
        device=device, dtype=dtype, requires_grad=has_backward,
    )
    v = torch.randn(
        batch_size, seqlen, nheads_kv, headdim_v,
        device=device, dtype=dtype, requires_grad=has_backward,
    )
    g = torch.randn(batch_size, seqlen, nheads, headdim_v, device=device, dtype=dtype)

    nFLOPS_fwd = flops(
        batch_size, nheads, seqlen, seqlen, headdim, headdim_v,
        causal=causal, window_size=window_size,
    )

    if varlen:
        q_unpad = rearrange(q.detach(), "b s h d -> (b s) h d").requires_grad_(has_backward)
        k_unpad = rearrange(k.detach(), "b s h d -> (b s) h d").requires_grad_(has_backward)
        v_unpad = rearrange(v.detach(), "b s h d -> (b s) h d").requires_grad_(has_backward)
        cu_seqlens_q = torch.arange(batch_size + 1, device=device, dtype=torch.int32) * seqlen
        cu_seqlens_k = torch.arange(batch_size + 1, device=device, dtype=torch.int32) * seqlen

    # ── FA4 forward ──────────────────────────────────────────────────────
    if do_forward:
        try:
            if varlen:
                fwd_fn = lambda: flash_attn_varlen_func(
                    q_unpad, k_unpad, v_unpad,
                    cu_seqlens_q, cu_seqlens_k,
                    max_seqlen_q=seqlen, max_seqlen_k=seqlen,
                    causal=causal, window_size=window_size, softcap=softcap,
                )
            else:
                fwd_fn = lambda: flash_attn_func(
                    q, k, v,
                    causal=causal, window_size=window_size, softcap=softcap,
                )

            t_fwd = time_fn(fwd_fn, warmup=warmup, rep=rep)
            tflops_fwd = nFLOPS_fwd / t_fwd / 1e12
            results["fa4_fwd_ms"] = t_fwd * 1e3
            results["fa4_fwd_tflops"] = tflops_fwd
        except Exception as e:
            results["fa4_fwd_error"] = str(e)

    # ── FA4 backward ─────────────────────────────────────────────────────
    if has_backward:
        try:
            if varlen:
                bwd_fwd_fn = lambda: flash_attn_varlen_func(
                    q_unpad, k_unpad, v_unpad,
                    cu_seqlens_q, cu_seqlens_k,
                    max_seqlen_q=seqlen, max_seqlen_k=seqlen,
                    causal=causal, window_size=window_size, softcap=softcap,
                    deterministic=deterministic,
                )
                bwd_fn = _make_bwd_fn(bwd_fwd_fn, g.reshape(-1, nheads, headdim_v), [q_unpad, k_unpad, v_unpad])
            else:
                bwd_fwd_fn = lambda: flash_attn_func(
                    q, k, v,
                    causal=causal, window_size=window_size, softcap=softcap,
                    deterministic=deterministic,
                )
                bwd_fn = _make_bwd_fn(bwd_fwd_fn, g, [q, k, v])

            t_bwd = time_fn(bwd_fn, warmup=warmup, rep=rep)
            nFLOPS_bwd = 2.5 * nFLOPS_fwd
            tflops_bwd = nFLOPS_bwd / t_bwd / 1e12
            results["fa4_bwd_ms"] = t_bwd * 1e3
            results["fa4_bwd_tflops"] = tflops_bwd
        except Exception as e:
            results["fa4_bwd_error"] = str(e)

    # ── cuDNN comparison (non-varlen, equal headdim only) ────────────────
    if do_cudnn and cudnn_fwd_setup is not None and not varlen and headdim == headdim_v:
        qt = q.detach().transpose(1, 2)
        kt = k.detach().transpose(1, 2)
        vt = v.detach().transpose(1, 2)
        gt = g.transpose(1, 2)
        window_left = window_size[0]

        try:
            cudnn_fwd, o_gpu, lse_gpu = cudnn_fwd_setup(qt, kt, vt, causal=causal, window_size_left=window_left)
            if do_forward:
                t_cudnn_fwd = time_fn(cudnn_fwd, warmup=warmup, rep=rep)
                results["cudnn_fwd_ms"] = t_cudnn_fwd * 1e3
                results["cudnn_fwd_tflops"] = nFLOPS_fwd / t_cudnn_fwd / 1e12

            if has_backward:
                cudnn_fwd()
                cudnn_bwd = cudnn_bwd_setup(qt, kt, vt, o_gpu, gt, lse_gpu, causal=causal, window_size_left=window_left)
                t_cudnn_bwd = time_fn(cudnn_bwd, warmup=warmup, rep=rep)
                nFLOPS_bwd = 2.5 * nFLOPS_fwd
                results["cudnn_bwd_ms"] = t_cudnn_bwd * 1e3
                results["cudnn_bwd_tflops"] = nFLOPS_bwd / t_cudnn_bwd / 1e12
        except Exception as e:
            results["cudnn_error"] = str(e)

    return results


# ── Output formatting ────────────────────────────────────────────────────────


def _fmt_tflops(val):
    if val is None:
        return "—"
    return f"{val:.0f}"


def _fmt_ms(val):
    if val is None:
        return "—"
    return f"{val:.2f}"


def _fmt_cell(ms, tflops):
    if ms is None:
        return "—"
    return f"{ms:.2f} / {tflops:.0f}"


def print_results_table(all_results, do_forward, do_backward, do_cudnn):
    """Print a formatted results table."""
    gpu = _get_gpu_name()
    print(f"\n{'=' * 100}")
    print(f"  FlashAttention-4 Benchmark  |  GPU: {gpu}")
    print(f"{'=' * 100}")

    if do_forward:
        _print_direction_table("FORWARD", all_results, "fwd", do_cudnn)
    if do_backward:
        _print_direction_table("BACKWARD (2.5x FLOPs)", all_results, "bwd", do_cudnn)


def _print_direction_table(title, all_results, direction, do_cudnn):
    fa4_ms_key = f"fa4_{direction}_ms"
    fa4_tf_key = f"fa4_{direction}_tflops"
    cudnn_ms_key = f"cudnn_{direction}_ms"
    cudnn_tf_key = f"cudnn_{direction}_tflops"

    has_cudnn = do_cudnn and any(cudnn_ms_key in r["results"] for r in all_results)

    hdim_w, causal_w, batch_w, seq_w, mha_w, dtype_w = 11, 6, 5, 7, 5, 5
    fa4_w = 18
    cudnn_w = 18 if has_cudnn else 0
    speedup_w = 8 if has_cudnn else 0

    header_parts = [
        f"{'hdim':>{hdim_w}}",
        f"{'csl':>{causal_w}}",
        f"{'B':>{batch_w}}",
        f"{'seqlen':>{seq_w}}",
        f"{'mha':>{mha_w}}",
        f"{'dtype':>{dtype_w}}",
        f"{'FA4 ms/TFLOPS':>{fa4_w}}",
    ]
    if has_cudnn:
        header_parts.append(f"{'cuDNN ms/TFLOPS':>{cudnn_w}}")
        header_parts.append(f"{'speedup':>{speedup_w}}")

    header = " ".join(header_parts)
    width = len(header)

    print(f"\n{'─' * width}")
    print(f"  {title} (ms / TFLOPS)")
    print(f"{'─' * width}")
    print(header)
    print(f"{'─' * width}")

    for entry in all_results:
        cfg = entry["config"]
        res = entry["results"]

        fa4_ms = res.get(fa4_ms_key)
        fa4_tf = res.get(fa4_tf_key)

        hdim_str = str(cfg["headdim"]) if cfg["headdim"] == cfg["headdim_v"] else f"{cfg['headdim']}-{cfg['headdim_v']}"
        mha_str = "MHA" if cfg["nheads"] == cfg["nheads_kv"] else f"G{cfg['nheads'] // cfg['nheads_kv']}"
        dtype_str = "bf16" if cfg["dtype"] == torch.bfloat16 else "fp16"

        row_parts = [
            f"{hdim_str:>{hdim_w}}",
            f"{str(cfg['causal']):>{causal_w}}",
            f"{cfg['batch_size']:>{batch_w}}",
            f"{cfg['seqlen']:>{seq_w}}",
            f"{mha_str:>{mha_w}}",
            f"{dtype_str:>{dtype_w}}",
            f"{_fmt_cell(fa4_ms, fa4_tf):>{fa4_w}}",
        ]

        if has_cudnn:
            cudnn_ms = res.get(cudnn_ms_key)
            cudnn_tf = res.get(cudnn_tf_key)
            row_parts.append(f"{_fmt_cell(cudnn_ms, cudnn_tf):>{cudnn_w}}")
            if fa4_ms is not None and cudnn_ms is not None and fa4_ms > 0:
                speedup = cudnn_ms / fa4_ms
                row_parts.append(f"{speedup:.2f}x".rjust(speedup_w))
            else:
                row_parts.append("—".rjust(speedup_w))

        print(" ".join(row_parts))

    print(f"{'─' * width}")


def write_csv(all_results, path, do_forward, do_backward, do_cudnn):
    """Write results to CSV."""
    import csv

    cols = [
        "headdim", "headdim_v", "nheads", "nheads_kv", "batch_size",
        "seqlen", "causal", "dtype", "varlen",
    ]
    if do_forward:
        cols += ["fa4_fwd_ms", "fa4_fwd_tflops"]
        if do_cudnn:
            cols += ["cudnn_fwd_ms", "cudnn_fwd_tflops"]
    if do_backward:
        cols += ["fa4_bwd_ms", "fa4_bwd_tflops"]
        if do_cudnn:
            cols += ["cudnn_bwd_ms", "cudnn_bwd_tflops"]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for entry in all_results:
            cfg = entry["config"]
            res = entry["results"]
            row = {
                "headdim": cfg["headdim"],
                "headdim_v": cfg["headdim_v"],
                "nheads": cfg["nheads"],
                "nheads_kv": cfg["nheads_kv"],
                "batch_size": cfg["batch_size"],
                "seqlen": cfg["seqlen"],
                "causal": cfg["causal"],
                "dtype": "bf16" if cfg["dtype"] == torch.bfloat16 else "fp16",
                "varlen": cfg["varlen"],
            }
            for k in cols:
                if k not in row:
                    row[k] = res.get(k, "")
            writer.writerow(row)
    print(f"\nResults saved to {path}")


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    args = parse_args()

    dtype = DTYPE_MAP[args.dtype]
    headdim_pairs = args.headdim
    seqlens = args.seqlen

    if args.causal == "true":
        causal_vals = [True]
    elif args.causal == "false":
        causal_vals = [False]
    else:
        causal_vals = [False, True]

    do_forward = not args.bwd_only
    do_backward = args.bwd or args.bwd_only
    if args.fwd_only:
        do_backward = False

    window_size = (args.window_left, args.window_right)

    torch.manual_seed(0)
    device = "cuda"

    gpu = _get_gpu_name()
    cc = torch.cuda.get_device_capability()
    print(f"GPU: {gpu} (SM{cc[0]}{cc[1]})")
    print(f"Dtype: {args.dtype} | Forward: {do_forward} | Backward: {do_backward}")
    print(f"Varlen: {args.varlen} | Deterministic: {args.deterministic}")
    if window_size != (None, None):
        print(f"Window size: left={window_size[0]}, right={window_size[1]}")
    print()

    all_results: List[dict] = []

    for headdim, headdim_v in headdim_pairs:
        nheads = args.nheads if args.nheads is not None else _auto_nheads(headdim)
        if args.nheads_kv is not None:
            nheads_kv = args.nheads_kv
        elif args.gqa_ratio is not None:
            nheads_kv = nheads // args.gqa_ratio
        else:
            nheads_kv = nheads

        for seqlen in seqlens:
            batch_size = (
                args.batch_size if args.batch_size is not None
                else max(1, args.total_tokens // seqlen)
            )

            for causal in causal_vals:
                cfg = {
                    "headdim": headdim,
                    "headdim_v": headdim_v,
                    "nheads": nheads,
                    "nheads_kv": nheads_kv,
                    "batch_size": batch_size,
                    "seqlen": seqlen,
                    "causal": causal,
                    "dtype": dtype,
                    "varlen": args.varlen,
                }

                hdim_str = str(headdim) if headdim == headdim_v else f"{headdim}-{headdim_v}"
                mha_str = "MHA" if nheads == nheads_kv else f"GQA{nheads}/{nheads_kv}"
                print(
                    f"Benchmarking: hdim={hdim_str}, seqlen={seqlen}, B={batch_size}, "
                    f"causal={causal}, {mha_str} ...",
                    flush=True,
                )

                time.sleep(0.2)
                results = benchmark_config(
                    seqlen=seqlen,
                    headdim=headdim,
                    headdim_v=headdim_v,
                    nheads=nheads,
                    nheads_kv=nheads_kv,
                    batch_size=batch_size,
                    dtype=dtype,
                    causal=causal,
                    window_size=window_size,
                    softcap=args.softcap,
                    deterministic=args.deterministic,
                    varlen=args.varlen,
                    warmup=args.warmup,
                    rep=args.rep,
                    do_backward=do_backward,
                    do_forward=do_forward,
                    do_cudnn=args.cudnn,
                )

                fa4_fwd = results.get("fa4_fwd_tflops")
                fa4_bwd = results.get("fa4_bwd_tflops")
                parts = []
                if fa4_fwd is not None:
                    parts.append(f"fwd={results['fa4_fwd_ms']:.2f}ms ({fa4_fwd:.0f} TFLOPS)")
                elif "fa4_fwd_error" in results:
                    parts.append(f"fwd=ERROR: {results['fa4_fwd_error'][:80]}")
                if fa4_bwd is not None:
                    parts.append(f"bwd={results['fa4_bwd_ms']:.2f}ms ({fa4_bwd:.0f} TFLOPS)")
                elif "fa4_bwd_error" in results:
                    parts.append(f"bwd=ERROR: {results['fa4_bwd_error'][:80]}")
                if parts:
                    print(f"  -> {' | '.join(parts)}")

                all_results.append({"config": cfg, "results": results})

    print_results_table(all_results, do_forward, do_backward, args.cudnn)

    if args.csv:
        write_csv(all_results, args.csv, do_forward, do_backward, args.cudnn)


if __name__ == "__main__":
    main()
