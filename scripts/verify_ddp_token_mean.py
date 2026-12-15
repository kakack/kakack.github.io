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
    """Pure-Python normalization equivalence test (explicitly simulates DDP 1/R average, K=1 and K=2)."""
    W, X0, y0, X1, y1 = _make_dataset(seed=20261208)
    D, V = len(W), len(W[0])
    _, N_all, g_all = _softmax_ce_grad_sum(W, X0 + X1, y0 + y1)
    _, n0, g0 = _softmax_ce_grad_sum(W, X0, y0)
    _, n1, g1 = _softmax_ce_grad_sum(W, X1, y1)
    assert (n0, n1, N_all) == (12, 3, 15)

    # K=2 gradient accumulation split: rank0=(7, 5), rank1=(2, 1) -> total N=15
    _, n0a, g0a = _softmax_ce_grad_sum(W, X0[:7], y0[:7])
    _, n0b, g0b = _softmax_ce_grad_sum(W, X0[7:], y0[7:])
    _, n1a, g1a = _softmax_ce_grad_sum(W, X1[:2], y1[:2])
    _, n1b, g1b = _softmax_ce_grad_sum(W, X1[2:], y1[2:])
    assert (n0a, n0b, n1a, n1b) == (7, 5, 2, 1)

    # K=2 empty micro-batch edge case: rank1 micro-batch 0 is all -100 (n=0), micro-batch 1 has all 3 valid targets
    _, n1_empty, g1_empty = _softmax_ce_grad_sum(W, X1[3:], y1[3:])
    _, n1_valid, g1_valid = _softmax_ce_grad_sum(W, X1[:3], y1[:3])
    assert (n1_empty, n1_valid) == (0, 3)

    R = 2
    N = n0 + n1
    g_ref = [[g_all[d][v] / N_all for v in range(V)] for d in range(D)]
    # Default DDP averages gradients across R ranks, so each rank scales by R * S_r / N:
    g_ddp_k1 = [[((R * g0[d][v] / N) + (R * g1[d][v] / N)) / R for v in range(V)] for d in range(D)]
    # K=2 accumulation: sum micro-batch grads locally under no_sync(), then DDP averages across R ranks:
    g_ddp_k2 = [
        [((R * g0a[d][v] / N + R * g0b[d][v] / N) + (R * g1a[d][v] / N + R * g1b[d][v] / N)) / R for v in range(V)]
        for d in range(D)
    ]
    # K=2 with an all-(-100) empty micro-batch on rank1: sum(0)/N stays finite (no local 0/0 NaN)
    g_ddp_k2_empty = [
        [((R * g0a[d][v] / N + R * g0b[d][v] / N) + (R * g1_empty[d][v] / N + R * g1_valid[d][v] / N)) / R for v in range(V)]
        for d in range(D)
    ]
    # Broken: each rank averages locally first, then DDP averages those means:
    g_ddp_bad = [[((g0[d][v] / n0) + (g1[d][v] / n1)) / R for v in range(V)] for d in range(D)]

    tol = 1e-12
    err_k1 = max(abs(g_ddp_k1[d][v] - g_ref[d][v]) for d in range(D) for v in range(V))
    err_k2 = max(abs(g_ddp_k2[d][v] - g_ref[d][v]) for d in range(D) for v in range(V))
    err_k2_empty = max(abs(g_ddp_k2_empty[d][v] - g_ref[d][v]) for d in range(D) for v in range(V))
    err_bad = max(abs(g_ddp_bad[d][v] - g_ref[d][v]) for d in range(D) for v in range(V))

    assert err_k1 <= tol, f"Expected K=1 <= {tol}, got {err_k1}"
    assert err_k2 <= tol, f"Expected K=2 <= {tol}, got {err_k2}"
    assert err_k2_empty <= tol, f"Expected K=2 empty micro-batch <= {tol}, got {err_k2_empty}"
    assert err_bad > 1e-2, f"Expected per-rank mean to diverge, got {err_bad}"

    print("[TEST TIER] 归一化等价性测试（Python 标准库模拟 DDP 1/R 平均，非多进程实测）")
    print(f"Python: {sys.version.split()[0]} | seed=20261208 | valid targets: rank0={n0}, rank1={n1}, global N={N}")
    print(f"K=1 R * local_sum / N        max_abs_grad_err = {err_k1:.3e} (tol={tol:.1e}) -> PASS")
    print(f"K=2 no_sync() R * sum / N    max_abs_grad_err = {err_k2:.3e} (tol={tol:.1e}) -> PASS")
    print(f"K=2 all-(-100) empty mb      max_abs_grad_err = {err_k2_empty:.3e} (tol={tol:.1e}) -> PASS")
    print(f"per-rank mean (broken)       max_abs_grad_err = {err_bad:.6f} (> 1e-2, diverges as expected) -> PASS")


def _ddp_worker(rank: int, world_size: int, port: int, W_init, shards, expected_local_counts, mode: str, out_q):
    from contextlib import nullcontext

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

        # Assert local valid target count on each rank, then compute global N via real all_reduce
        n_local = int((y_t != -100).sum().item())
        assert n_local == expected_local_counts[rank], f"rank {rank}: expected {expected_local_counts[rank]}, got {n_local}"
        n_valid_t = torch.tensor(n_local, dtype=torch.long)
        dist.all_reduce(n_valid_t, op=dist.ReduceOp.SUM)
        n_global = int(n_valid_t.item())
        assert n_global == sum(expected_local_counts), f"Expected N={sum(expected_local_counts)}, got {n_global}"

        if mode == "global_token_mean_k1":
            logits = ddp_model(X_t)
            loss_sum = F.cross_entropy(logits, y_t, ignore_index=-100, reduction="sum")
            ((world_size * loss_sum) / n_global).backward()
        elif mode == "global_token_mean_k2_nosync":
            # K=2 micro-batches per rank: rank0=(7, 5), rank1=(2, 1) valid targets; step 0 uses no_sync()
            split = 7 if rank == 0 else 2
            micro_batches = [(X_t[:split], y_t[:split]), (X_t[split:], y_t[split:])]
            for k, (xm, ym) in enumerate(micro_batches):
                ctx = ddp_model.no_sync() if k == 0 else nullcontext()
                with ctx:
                    loss_sum = F.cross_entropy(ddp_model(xm), ym, ignore_index=-100, reduction="sum")
                    ((world_size * loss_sum) / n_global).backward()
        elif mode == "global_token_mean_k2_empty_mb":
            # K=2 where rank1 micro-batch 0 has 0 valid targets (all -100): reduction="sum" produces 0.0 (no NaN)
            if rank == 0:
                micro_batches = [(X_t[:7], y_t[:7]), (X_t[7:], y_t[7:])]
            else:
                micro_batches = [(X_t[3:], y_t[3:]), (X_t[:3], y_t[:3])]
            for k, (xm, ym) in enumerate(micro_batches):
                ctx = ddp_model.no_sync() if k == 0 else nullcontext()
                with ctx:
                    loss_sum = F.cross_entropy(ddp_model(xm), ym, ignore_index=-100, reduction="sum")
                    ((world_size * loss_sum) / n_global).backward()
        else:
            loss = F.cross_entropy(ddp_model(X_t), y_t, ignore_index=-100, reduction="mean")
            loss.backward()

        if rank == 0:
            out_q.put((ddp_model.module.weight.grad.detach().cpu().tolist(), n_local, n_global))
        else:
            out_q.put((None, n_local, n_global))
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
    expected_local = (12, 3)
    # Single-process reference
    lin = nn.Linear(D, V, bias=False).double()
    with torch.no_grad():
        lin.weight.copy_(torch.tensor(W, dtype=torch.float64).T)
    X_all = torch.tensor(X0 + X1, dtype=torch.float64)
    y_all = torch.tensor(y0 + y1, dtype=torch.long)
    F.cross_entropy(lin(X_all), y_all, ignore_index=-100, reduction="mean").backward()
    g_ref = lin.weight.grad.detach()

    ctx = mp.get_context("spawn")
    shards = [(X0, y0), (X1, y1)]

    def _run_mode(mode: str):
        q = ctx.Queue()
        port = _find_free_port()
        mp.spawn(_ddp_worker, args=(2, port, W, shards, expected_local, mode, q), nprocs=2, join=True)
        res = [q.get(), q.get()]
        grad_list = next(g for g, _, _ in res if g is not None)
        local_counts = sorted((n for _, n, _ in res), reverse=True)
        n_global = res[0][2]
        assert local_counts == [12, 3] and n_global == 15
        return torch.tensor(grad_list, dtype=torch.float64)

    g_k1 = _run_mode("global_token_mean_k1")
    g_k2 = _run_mode("global_token_mean_k2_nosync")
    g_k2_empty = _run_mode("global_token_mean_k2_empty_mb")
    g_bad = _run_mode("per_rank_mean")

    tol = 1e-12
    err_k1 = (g_k1 - g_ref).abs().max().item()
    err_k2 = (g_k2 - g_ref).abs().max().item()
    err_k2_empty = (g_k2_empty - g_ref).abs().max().item()
    err_bad = (g_bad - g_ref).abs().max().item()
    assert err_k1 <= tol, f"Expected K=1 <= {tol}, got {err_k1}"
    assert err_k2 <= tol, f"Expected K=2 <= {tol}, got {err_k2}"
    assert err_k2_empty <= tol, f"Expected K=2 empty mb <= {tol}, got {err_k2_empty}"
    assert err_bad > 1e-2, f"Expected per-rank mean to diverge, got {err_bad}"

    print(f"[TEST TIER] 真实 2 进程 CPU Gloo DDP 实测 (torch=={torch.__version__})")
    print(f"Python: {sys.version.split()[0]} | seed=20261208 | asserted valid targets: rank0={expected_local[0]}, rank1={expected_local[1]}, global N=15")
    print(f"K=1 R * local_sum / N        max_abs_grad_err = {err_k1:.3e} (tol={tol:.1e}) -> PASS")
    print(f"K=2 no_sync() R * sum / N    max_abs_grad_err = {err_k2:.3e} (tol={tol:.1e}) -> PASS")
    print(f"K=2 all-(-100) empty mb      max_abs_grad_err = {err_k2_empty:.3e} (tol={tol:.1e}) -> PASS")
    print(f"per-rank mean (broken)       max_abs_grad_err = {err_bad:.6f} (> 1e-2, diverges as expected) -> PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-ddp", action="store_true", help="Run real 2-process CPU Gloo DDP (requires torch)")
    args = parser.parse_args()
    if args.real_ddp:
        run_real_ddp_test()
    else:
        run_equivalence_test()
