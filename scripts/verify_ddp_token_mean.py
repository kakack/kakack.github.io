#!/usr/bin/env python3
"""Verify global token-mean gradient normalization across asymmetric DDP ranks.

Usage (from repository root):
  # 1) Normalization equivalence test (Python >= 3.10 stdlib only; simulates DDP mean):
  python3 scripts/verify_ddp_token_mean.py

  # 2) Real 2-process CPU Gloo DDP test (requires torch >= 2.1):
  python3 scripts/verify_ddp_token_mean.py --real-ddp
"""
from __future__ import annotations

import argparse
import math
import os
import random
import socket
import sys


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_dataset(seed: int = 20261208):
    """Fixed-seed toy shifted LM batches: rank 0 has 12 valid targets, rank 1 has 3."""
    rng = random.Random(seed)
    D, V = 4, 5
    W = [[rng.uniform(-0.4, 0.4) for _ in range(V)] for _ in range(D)]
    # Rank 0: 12 valid targets + 0 ignored
    X0 = [[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(12)]
    y0 = [rng.randrange(V) for _ in range(12)]
    # Rank 1: 3 valid targets + 5 ignored (-100) to simulate heavy masking / short shard
    X1 = [[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(8)]
    y1 = [rng.randrange(V) for _ in range(3)] + [-100] * 5
    return W, X0, y0, X1, y1


def _softmax_ce_grad_sum(W, X, y):
    D, V = len(W), len(W[0])
    grad = [[0.0] * V for _ in range(D)]
    loss_sum = 0.0
    n_valid = 0
    for x, t in zip(X, y):
        if t == -100:
            continue
        n_valid += 1
        z = [sum(x[d] * W[d][v] for d in range(D)) for v in range(V)]
        m = max(z)
        ex = [math.exp(v - m) for v in z]
        s = sum(ex)
        p = [v / s for v in ex]
        loss_sum += -math.log(p[t])
        for d in range(D):
            for v in range(V):
                grad[d][v] += x[d] * (p[v] - (1.0 if v == t else 0.0))
    return loss_sum, n_valid, grad


def run_equivalence_test() -> None:
    """Pure-Python normalization equivalence test (explicitly simulates DDP 1/R average)."""
    W, X0, y0, X1, y1 = _make_dataset(seed=20261208)
    D, V = len(W), len(W[0])
    _, N_all, g_all = _softmax_ce_grad_sum(W, X0 + X1, y0 + y1)
    _, n0, g0 = _softmax_ce_grad_sum(W, X0, y0)
    _, n1, g1 = _softmax_ce_grad_sum(W, X1, y1)
    assert (n0, n1, N_all) == (12, 3, 15)

    R = 2
    N = n0 + n1
    g_ref = [[g_all[d][v] / N_all for v in range(V)] for d in range(D)]
    # Default DDP averages gradients across R ranks, so each rank scales by R * S_r / N:
    g_ddp_ok = [[((R * g0[d][v] / N) + (R * g1[d][v] / N)) / R for v in range(V)] for d in range(D)]
    # Broken: each rank averages locally first, then DDP averages those means:
    g_ddp_bad = [[((g0[d][v] / n0) + (g1[d][v] / n1)) / R for v in range(V)] for d in range(D)]

    tol = 1e-12
    err_ok = max(abs(g_ddp_ok[d][v] - g_ref[d][v]) for d in range(D) for v in range(V))
    err_bad = max(abs(g_ddp_bad[d][v] - g_ref[d][v]) for d in range(D) for v in range(V))

    assert err_ok <= tol, f"Expected <= {tol}, got {err_ok}"
    assert err_bad > 1e-2, f"Expected per-rank mean to diverge, got {err_bad}"

    print("[TEST TIER] 归一化等价性测试（Python 标准库模拟 DDP 1/R 平均，非多进程实测）")
    print(f"Python: {sys.version.split()[0]} | seed=20261208 | valid targets: rank0={n0}, rank1={n1}, global N={N}")
    print(f"R * local_sum / N max_abs_grad_err = {err_ok:.3e} (tol={tol:.1e}) -> PASS")
    print(f"per-rank mean     max_abs_grad_err = {err_bad:.6f} (> 1e-2, diverges as expected) -> PASS")


def _ddp_worker(rank: int, world_size: int, port: int, W_init, shards, expected_N_global: int, mode: str, out_q):
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        D, V = len(W_init), len(W_init[0])
        # Convert module to float64 BEFORE copying W_init so weights match single-process ref bit-for-bit
        lin = nn.Linear(D, V, bias=False).double()
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(W_init, dtype=torch.float64).T)
        ddp_model = DDP(lin)
        X_r, y_r = shards[rank]
        X_t = torch.tensor(X_r, dtype=torch.float64)
        y_t = torch.tensor(y_r, dtype=torch.long)

        # Compute global valid target count via all_reduce across ranks
        n_valid_t = (y_t != -100).sum().to(dtype=torch.long)
        dist.all_reduce(n_valid_t, op=dist.ReduceOp.SUM)
        n_global = int(n_valid_t.item())
        assert n_global == expected_N_global, f"Expected N={expected_N_global}, got {n_global}"

        logits = ddp_model(X_t)
        if mode == "global_token_mean":
            loss_sum = F.cross_entropy(logits, y_t, ignore_index=-100, reduction="sum")
            loss = (world_size * loss_sum) / n_global
        else:
            loss = F.cross_entropy(logits, y_t, ignore_index=-100, reduction="mean")
        loss.backward()
        if rank == 0:
            out_q.put(ddp_model.module.weight.grad.detach().cpu().tolist())
    finally:
        dist.destroy_process_group()


def run_real_ddp_test() -> None:
    try:
        import torch
        import torch.multiprocessing as mp
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        print("[SKIPPED / MISSING DEPENDENCY] --real-ddp 需要 PyTorch (torch>=2.1, CPU Gloo)，当前环境未安装 torch。", file=sys.stderr)
        sys.exit(2)

    W, X0, y0, X1, y1 = _make_dataset(seed=20261208)
    D, V = len(W), len(W[0])
    # Single-process reference
    lin = nn.Linear(D, V, bias=False).double()
    with torch.no_grad():
        lin.weight.copy_(torch.tensor(W, dtype=torch.float64).T)
    X_all = torch.tensor(X0 + X1, dtype=torch.float64)
    y_all = torch.tensor(y0 + y1, dtype=torch.long)
    F.cross_entropy(lin(X_all), y_all, ignore_index=-100, reduction="mean").backward()
    g_ref = lin.weight.grad.detach()

    ctx = mp.get_context("spawn")
    q_ok, q_bad = ctx.Queue(), ctx.Queue()
    shards = [(X0, y0), (X1, y1)]
    port_ok = _find_free_port()
    mp.spawn(_ddp_worker, args=(2, port_ok, W, shards, 15, "global_token_mean", q_ok), nprocs=2, join=True)
    port_bad = _find_free_port()
    mp.spawn(_ddp_worker, args=(2, port_bad, W, shards, 15, "per_rank_mean", q_bad), nprocs=2, join=True)
    g_ok = torch.tensor(q_ok.get(), dtype=torch.float64)
    g_bad = torch.tensor(q_bad.get(), dtype=torch.float64)

    tol = 1e-12
    err_ok = (g_ok - g_ref).abs().max().item()
    err_bad = (g_bad - g_ref).abs().max().item()
    assert err_ok <= tol, f"Expected <= {tol}, got {err_ok}"
    assert err_bad > 1e-2, f"Expected per-rank mean to diverge, got {err_bad}"

    print(f"[TEST TIER] 真实 2 进程 CPU Gloo DDP 实测 (torch=={torch.__version__})")
    print(f"Python: {sys.version.split()[0]} | seed=20261208 | valid targets: rank0=12, rank1=3, global N=15")
    print(f"R * local_sum / N max_abs_grad_err = {err_ok:.3e} (tol={tol:.1e}) -> PASS")
    print(f"per-rank mean     max_abs_grad_err = {err_bad:.6f} (> 1e-2, diverges as expected) -> PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-ddp", action="store_true", help="Run real 2-process CPU Gloo DDP (requires torch)")
    args = parser.parse_args()
    if args.real_ddp:
        run_real_ddp_test()
    else:
        run_equivalence_test()
