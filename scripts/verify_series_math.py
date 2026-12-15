#!/usr/bin/env python3
"""Verify numerical checks across Parts 1–8 (Python >= 3.10 stdlib only).

Usage (from repository root):
  python3 scripts/verify_series_math.py
"""
from __future__ import annotations

import math
import random


def verify_part1_data() -> None:
    """Check the funnel denominators, packed shift, global sample order and byte offsets."""
    counts = [1_000_000, 820_000, 620_000, 440_000, 300_000]
    rates = [(a-b)/a for a, b in zip(counts, counts[1:])]
    assert [round(100*r, 1) for r in rates] == [18., 24.4, 29., 31.8]
    assert sum(rates) > 1 and math.isclose(math.prod(1-r for r in rates), .3)
    assert round(1-(1-.86**8)**14, 4) == .9931
    def shingles(order):
        stream = [100*i+j for i in order for j in range(100)]
        return {tuple(stream[k:k+5]) for k in range(len(stream)-4)}
    a, b = shingles(range(10)), shingles(reversed(range(10)))
    assert (len(a), len(b), len(a & b), len(a | b)) == (996, 996, 960, 1032)
    s = len(a & b) / len(a | b)
    assert round(100*(1-(1-s**8)**14), 3) == 99.999
    assert 1934458880+1024*4 == 1934462976 and 1172-1024 == 148
    assert round(100*(18/35 - 12/29), 1) == 10.0
    assert round(100_000*4096*2/2**20) == 781
    ids, doc = [11,12,2,21,2], [0,0,0,1,1]
    labels = [ids[i] if doc[i-1] == doc[i] else -100 for i in range(1, len(ids))]
    assert labels == [12,2,-100,2]
    def window(start, dp, local_batch, accum):
        return [start+(m*dp+r)*local_batch+j for m in range(accum)
                for r in range(dp) for j in range(local_batch)]
    assert window(8,2,2,2) == list(range(8,16))
    before = window(0,2,2,2) + window(8,2,2,2)
    prefetched = window(16,2,2,2)
    after = window(len(before),4,2,1)
    assert after == prefetched and before+after == list(range(24))
    assert window(len(before+prefetched),2,2,2)[0] == 24 != after[0]
    print("=== Part 1 §§4.8, 4.13–15: MinHash, filtering, token share, packed labels, resume -> PASS")



def verify_part4_and_5() -> None:
    """Part 4 §§2, 4 and Part 5 §§1–4: reduction, LoRA, Bradley–Terry, RLOO, DPO."""
    assert (1/40)/(1/4000) == 100
    assert 100*20 == 10*400/2
    assert 16*2*4096 == 131072 and 131072/(4096**2) == .0078125
    def bt(a, b):
        return 1 / (1 + math.exp(b - a))
    assert [round(100*bt(a,b), 1) for a,b in ((2,1),(1,0),(2,0))] == [73.1, 73.1, 88.1]
    for beta in (.1, 1., 10.):
        optimum = math.log(99)/beta
        assert math.isclose(bt(beta*optimum, 0), .99)
    rewards = [1., 0., 0.]
    k = len(rewards)
    loo = [x - (sum(rewards)-x)/(k-1) for x in rewards]
    assert loo == [1., -.5, -.5]
    assert all(math.isclose(a, k/(k-1)*(x-sum(rewards)/k)) for a,x in zip(loo,rewards))
    delta = (-3 - (-2)) - (-4 - (-2.5))
    assert round(math.log1p(math.exp(-delta)), 4) == .4741
    assert round(1/(1+math.exp(delta)), 3) == .378
    print("=== Parts 4–5: shifted reduction, LoRA size, Bradley-Terry, leave-one-out and DPO -> PASS")


def verify_part8_signals() -> None:
    """Fixed prefix: compare soft-target and score-function gradients to central differences."""
    teacher, student = ([math.log(x) for x in a] for a in
                        ((.6, .39, .01), (.6, .01, .39)))

    def probs(logits, tau):
        exps = [math.exp(x / tau) for x in logits]
        return [x / sum(exps) for x in exps]

    def kl(p, q):
        return sum(x * math.log(x / y) for x, y in zip(p, q))

    for tau in (1.0, 3.0):
        p, q = probs(teacher, tau), probs(student, tau)
        for i in range(3):
            def at(delta, reverse):
                z = student.copy()
                z[i] += delta
                s = probs(z, tau)
                return tau**2 * (kl(s, p) if reverse else kl(p, s))

            h = 1e-5
            for rev in (True, False):
                fd = (at(h, rev) - at(-h, rev)) / (2*h)
                if rev:
                    # Enumerate all actions. Hold the log-ratio reward and the prefix fixed.
                    grad = -tau * sum(q[a] * math.log(p[a]/q[a]) * ((i == a)-q[i])
                                      for a in range(3))
                    assert abs(sum(q[a]*((i == a)-q[i]) for a in range(3))) < 1e-12
                else:
                    grad = tau * (q[i]-p[i])
                assert math.isclose(grad, fd, abs_tol=1e-9)
    assert round(.55 / .8, 4) == .6875 and math.isclose(1-.8**2, .36)
    assert (256_000*2, 256*(4+2)) == (512_000, 1_536)
    assert 2048 + 6144 + 1 == 8192 + 1
    print("=== Part 8 §§1–2: forward and reverse KL, sampled gradient, storage, EOS -> PASS")


def verify_part8_reference() -> None:
    """One joint table for (old, A, B); check all three reported pairs are compatible."""
    # At 250 old successes: 8 both lose; among 250 old failures, 23 both win.
    cells = {(1, 1, 1): 242, (1, 0, 0): 8, (0, 1, 1): 23, (0, 1, 0): 17,
             (0, 0, 1): 14, (0, 0, 0): 196}
    n = sum(cells.values())
    assert n == 500
    for i, j, wins, losses, lb in ((1,0,40,8,4.17), (2,0,37,8,3.63), (2,1,14,17,-2.43)):
        b = sum(v for k, v in cells.items() if k[i] > k[j])
        c = sum(v for k, v in cells.items() if k[i] < k[j])
        assert (b, c) == (wins, losses)
        se = math.sqrt(b+c-(b-c)**2/n)/n
        assert round(100*((b-c)/n-1.6448536269514722*se), 2) == lb
    print("=== Part 8 §4.2: three paired lower bounds from one joint table -> PASS")



def verify_part8_non_inferiority() -> None:
    """Item 1 (Part 8 §4.2): paired McNemar vs non-inferiority one-sided 95% lower bound."""
    n = 500
    b, c = 14, 17  # B wins / B loses; ties = 469
    ties = n - b - c
    assert ties == 469

    diff = (b - c) / n  # -0.006 (-0.6 pt)
    # Two-sided exact McNemar p-value
    m = b + c
    k = min(b, c)
    p_mcnemar = min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) / (2**m))

    # Paired normal approximation SE for independent binary differences d_i in {+1, 0, -1}
    se_mle = math.sqrt(((b + c) - ((b - c) ** 2) / n) / (n * n))
    se_sample = math.sqrt(((b + c) - ((b - c) ** 2) / n) / (n * (n - 1)))
    z95 = 1.6448536269514722  # Phi^{-1}(0.95)
    lb95_mle = diff - z95 * se_mle
    lb95_sample = diff - z95 * se_sample

    # Also compute deterministic paired bootstrap (10,000 resamples) as an independent check
    rng = random.Random(20261208)
    d_vec = [1] * b + [-1] * c + [0] * ties
    boot_diffs = sorted(sum(d_vec[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
    lb95_boot = boot_diffs[int(0.05 * len(boot_diffs))]

    margin = -0.015  # -1.5 pt non-inferiority margin
    assert abs(diff - (-0.006)) < 1e-12
    assert abs(p_mcnemar - 0.720100131817162) < 1e-9
    assert lb95_mle < margin and lb95_sample < margin and lb95_boot < margin

    print("=== Item 1 (Part 8 §4.2): Non-inferiority vs McNemar (n=500, b=14, c=17, ties=469) ===")
    print(f"  paired diff                  = {diff*100:+.2f} pt")
    print(f"  exact two-sided McNemar p    = {p_mcnemar:.6f}")
    print(f"  one-sided 95% LB (normal)    = {lb95_mle*100:+.2f} pt (n-1 SE: {lb95_sample*100:+.2f} pt)")
    print(f"  one-sided 95% LB (bootstrap) = {lb95_boot*100:+.2f} pt")
    print(f"  margin = {margin*100:+.2f} pt -> LB < margin => CANNOT claim non-inferiority -> PASS")


def verify_part5_ipo_normalization() -> None:
    """Item 3 (Part 5 §4.1): TRL v0.19.1 IPO length normalization before squaring vs broken post-square."""
    len_w, len_l = 2, 4
    pi_w, pi_l = -3.0, -4.0
    ref_w, ref_l = -2.0, -2.5
    beta = 1.0

    # Correct TRL v0.19.1 order: average log-probs per completion first, then relative diff, then square
    avg_pi_w, avg_pi_l = pi_w / len_w, pi_l / len_l
    avg_ref_w, avg_ref_l = ref_w / len_w, ref_l / len_l
    rel_diff_ok = (avg_pi_w - avg_ref_w) - (avg_pi_l - avg_ref_l)
    ipo_loss_ok = (rel_diff_ok - 1.0 / (2.0 * beta)) ** 2

    # Broken order: compute unnormalized squared IPO loss first, then divide by length
    rel_diff_unnorm = (pi_w - ref_w) - (pi_l - ref_l)
    ipo_loss_wrong_by_w = ((rel_diff_unnorm - 1.0 / (2.0 * beta)) ** 2) / len_w
    ipo_loss_wrong_by_avg = ((rel_diff_unnorm - 1.0 / (2.0 * beta)) ** 2) / ((len_w + len_l) / 2.0)

    assert abs(rel_diff_ok - (-0.125)) < 1e-12
    assert abs(ipo_loss_ok - 0.390625) < 1e-12
    assert abs(ipo_loss_wrong_by_w - ipo_loss_ok) > 0.3
    assert abs(ipo_loss_wrong_by_avg - ipo_loss_ok) > 0.3

    print("=== Item 3 (Part 5 §4.1): TRL v0.19.1 IPO Length Normalization ===")
    print(f"  correct (norm before square): rel_diff={rel_diff_ok:.3f}, loss={ipo_loss_ok:.6f}")
    print(f"  wrong   (divide after sq):    rel_diff={rel_diff_unnorm:+.3f}, loss={ipo_loss_wrong_by_w:.6f} (detected mismatch) -> PASS")


def verify_part6_oracle_vs_selector() -> None:
    """Item 4 (Part 6 §6.1): incomplete public tests vs oracle pass@2."""
    candidates = [
        {"id": "cand_1", "passes_public_tests": True, "truly_correct": False},
        {"id": "cand_2", "passes_public_tests": True, "truly_correct": True},
    ]
    oracle_pass_at_2 = int(any(c["truly_correct"] for c in candidates))
    # Public-test selector picks first green candidate -> cand_1 (wrong!)
    public_selected = next(c for c in candidates if c["passes_public_tests"])
    delivered_public = int(public_selected["truly_correct"])
    # Perfect selector always picks a truly correct candidate if one exists
    perfect_selected = next((c for c in candidates if c["truly_correct"]), candidates[0])
    delivered_perfect = int(perfect_selected["truly_correct"])

    assert oracle_pass_at_2 == 1 and delivered_public == 0 and delivered_perfect == 1
    print("=== Item 4 (Part 6 §6.1): Executable Verifier vs Oracle pass@2 ===")
    print(f"  oracle pass@2={oracle_pass_at_2}, public-test selector delivered={delivered_public}, perfect selector={delivered_perfect} -> PASS")


def verify_part6_kl_and_aggregation() -> None:
    """Part 6 §2.2 & §2.3: k3 vs V3.2 unbiased KL gradient, and 3 loss aggregation weights."""
    # 1) Binary fixed-prefix KL gradient check: p = sigmoid(z) = 0.8, q = 0.5, b = 0.6
    p0, q0, b0 = 0.8, 0.5, 0.6
    z0 = math.log(p0 / (1.0 - p0))
    eps = 1e-5

    def sigmoid(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-z))

    def kl_rev(p: float, q: float) -> float:
        return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))

    def kl_fwd(p: float, q: float) -> float:
        return q * math.log(q / p) + (1.0 - q) * math.log((1.0 - q) / (1.0 - p))

    def k3_term(p: float, q: float) -> float:
        u = q / p
        return u - math.log(u) - 1.0

    # Expected k3 with sampling weight fixed at p0 (only differentiate k3) -> forward KL grad
    def exp_k3_fixed_p(z: float) -> float:
        p = sigmoid(z)
        return p0 * k3_term(p, q0) + (1.0 - p0) * k3_term(1.0 - p, 1.0 - q0)

    # Expected V3.2 (p/b)*k3 under old policy b0 (keep grad through p/b) -> reverse KL grad
    def exp_v32_under_b(z: float) -> float:
        p = sigmoid(z)
        t1 = (p / b0) * k3_term(p, q0)
        t0 = ((1.0 - p) / (1.0 - b0)) * k3_term(1.0 - p, 1.0 - q0)
        return b0 * t1 + (1.0 - b0) * t0

    d_kl_fwd = (kl_fwd(sigmoid(z0 + eps), q0) - kl_fwd(sigmoid(z0 - eps), q0)) / (2 * eps)
    d_kl_rev = (kl_rev(sigmoid(z0 + eps), q0) - kl_rev(sigmoid(z0 - eps), q0)) / (2 * eps)
    d_k3_fixed = (exp_k3_fixed_p(z0 + eps) - exp_k3_fixed_p(z0 - eps)) / (2 * eps)
    d_v32_b = (exp_v32_under_b(z0 + eps) - exp_v32_under_b(z0 - eps)) / (2 * eps)

    assert abs(d_k3_fixed - 0.3) < 1e-8 and abs(d_k3_fixed - d_kl_fwd) < 1e-8
    assert abs(d_v32_b - 0.2218070977791825) < 1e-8 and abs(d_v32_b - d_kl_rev) < 1e-8

    # 2) Four-response aggregation weights computed from response lengths: Prompt A = (100, 900), Prompt B = (2000, 2000)
    prompts = [[100, 900], [2000, 2000]]
    n_prompts = len(prompts)
    # Weight multiplying each response's average token loss (l_i * per_tok_weight):
    w_seq_mean = [1.0 / (n_prompts * len(g)) for g in prompts for _ in g]
    w_dapo_group = [(1.0 / n_prompts) * (l / sum(g)) for g in prompts for l in g]
    total_toks = sum(sum(g) for g in prompts)
    w_verl_global = [l / total_toks for g in prompts for l in g]

    assert [round(w * 100, 2) for w in w_seq_mean] == [25.0, 25.0, 25.0, 25.0]
    assert [round(w * 100, 2) for w in w_dapo_group] == [5.0, 45.0, 25.0, 25.0]
    assert [round(w * 100, 2) for w in w_verl_global] == [2.0, 18.0, 40.0, 40.0]

    # 3) DAPO Soft Overlong Punishment boundaries (L_max=20480, L_cache=4096)
    l_max, l_cache = 20480, 4096
    def dapo_len_reward(length: int) -> float:
        if length <= l_max - l_cache:
            return 0.0
        if length <= l_max:
            return ((l_max - l_cache) - length) / l_cache
        return -1.0

    assert dapo_len_reward(16384) == 0.0
    assert dapo_len_reward(18432) == -0.5
    assert dapo_len_reward(20480) == -1.0

    # 4) CISPO detached clip gradient check (M1 Eq. 5: ratio_cap = 1 + eps_hi_is)
    # 2 responses of 1 token each, rewards=[1, 0], pop std=0.5 -> adv=[+1, -1], eps_hi_is=0.2 -> cap=1.2
    rewards = [1.0, 0.0]
    mean_r = sum(rewards) / len(rewards)
    std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
    adv = [(r - mean_r) / std_r for r in rewards]  # [+1.0, -1.0]
    eps_hi_is = 0.2
    ratio_cap = 1.0 + eps_hi_is  # 1.2
    for ratio_val, expected_grad in [(1.0, (-0.5, 0.5)), (1.4, (-0.6, 0.6))]:
        w = min(ratio_val, ratio_cap)
        # loss = -(sum_i w * adv_i * logp_i) / 2 => d(loss)/d(logp_i) = -(w * adv_i) / 2
        grads = tuple(-(w * a) / 2.0 for a in adv)
        assert all(abs(g - e) < 1e-12 for g, e in zip(grads, expected_grad)), (grads, expected_grad)

    print("=== Part 6 §2.2, §2.3, §4.1 & §4.3: KL, Aggregation, DAPO Overlong & CISPO ===")
    print(f"  fixed-sample k3 grad={d_k3_fixed:.6f} == forward KL grad={d_kl_fwd:.6f}")
    print(f"  V3.2 (p/b)*k3 grad  ={d_v32_b:.6f} == reverse KL grad={d_kl_rev:.6f}")
    print(f"  seq-mean={w_seq_mean} | dapo-group={w_dapo_group} | verl-global={w_verl_global}")
    print("  DAPO soft overlong (16384/18432/20480 -> 0/-0.5/-1) & CISPO cap=1+eps grads PASS")


def build_trajectory_masks(token_ids, sft_target_spans, sampled_segments):
    """单个视图，位置 0 留给前缀。返回与 logits[:-1] 对齐的三列。"""
    n = len(token_ids)
    if n < 2:
        raise ValueError("需要前缀和至少一个后续位置")
    sft_labels = [-100] * n
    action_mask = [0] * n
    behavior_logprobs = [0.0] * n

    for start, end in sft_target_spans:
        if not 1 <= start < end <= n:
            raise ValueError("SFT 目标越界或没有前置 logit")
        sft_labels[start:end] = token_ids[start:end]

    total = 0
    for seg in sampled_segments:
        start, end = seg["token_span"]
        lps = seg["logprobs"]
        if not 1 <= start < end <= n or len(lps) != end - start:
            raise ValueError("动作区间或行为概率数量错误")
        if seg.get("policy_version") is None or any(action_mask[start:end]):
            raise ValueError("动作缺少策略版本或重复计分")
        action_mask[start:end] = [1] * len(lps)
        behavior_logprobs[start:end] = lps
        total += len(lps)

    assert sum(action_mask[1:]) == total
    return sft_labels[1:], action_mask[1:], behavior_logprobs[1:]


def verify_part7_zero_reward_and_baseline() -> None:
    """Part 7 §1.2, §2.3, §3.1-3.2, §5.1 & §5.4: masks/shift, R=0/baseline, pass@k/pass^k, McNemar, slot occupancy & GLM-5 bounds."""
    # 1) R=0 with b=0 vs b>0, and GRPO all-zero group with KL
    adv_b0 = 0.0 - 0.0
    adv_bpos = 0.0 - 0.5
    assert adv_b0 == 0.0 and adv_bpos == -0.5

    rewards = [0.0, 0.0, 0.0, 0.0]
    mean_r = sum(rewards) / len(rewards)
    adv_grpo = [r - mean_r for r in rewards]
    assert all(a == 0.0 for a in adv_grpo)
    logp, logp_ref = -1.2, -0.8
    u = math.exp(logp_ref - logp)
    dkl_dlogp = 1.0 - u
    assert abs(dkl_dlogp) > 0.1

    # 2) Inputs match the 10-token, two-version example in Part 7 §1.4.
    token_ids = list(range(10, 20))
    segments = [
        {"token_span": (4, 7), "policy_version": 1840, "logprobs": [-0.3, -0.5, -0.2]},
        {"token_span": (7, 9), "policy_version": 1843, "logprobs": [-0.4, -0.1]},
    ]
    labels, mask, lps = build_trajectory_masks(token_ids, [(2, 10)], segments)
    assert labels == [-100, 12, 13, 14, 15, 16, 17, 18, 19]
    assert mask == [0, 0, 0, 1, 1, 1, 1, 1, 0]
    assert lps == [0., 0., 0., -0.3, -0.5, -0.2, -0.4, -0.1, 0.]

    # The same ID (12) appears in a tool observation and an action.
    example = {"token_span": (3, 4), "policy_version": 0, "logprobs": [-0.4]}
    assert build_trajectory_masks([1, 12, 2, 12], [(3, 4)], [example]) == (
        [-100, -100, 12], [0, 0, 1], [0., 0., -0.4])
    for spans, samples in [
        ([(0, 1)], []), ([(-1, 0)], []), ([(9, 11)], []),
        ([], [dict(example, token_span=(0, 1))]),
        ([], [dict(example, token_span=(-1, 0))]),
        ([], [dict(example, token_span=(10, 11))]),
        ([], [dict(example, logprobs=[])]),
        ([], [dict(example, policy_version=None)]),
        ([], [example, example]),
    ]:
        try:
            build_trajectory_masks(token_ids, spans, samples)
        except ValueError:
            continue
        raise AssertionError((spans, samples))

    # For a 1-success group of 4, centering includes the sample itself.
    assert 1 - 1 / 4 == (4 - 1) / 4 * (1 - 0)
    assert 0 - 1 / 4 == (4 - 1) / 4 * (0 - 1 / 3)
    assert 1.0 - math.exp(logp - logp) == 0  # KL sample derivative at equality

    # 3) pass@k & pass^k unbiased estimators (require 1 <= k <= n), binomial expectation, n<k guard & polarized Jensen case
    def pass_rates(n_runs: int, c_ok: int, k: int) -> tuple[float, float]:
        if not 1 <= k <= n_runs or not 0 <= c_ok <= n_runs:
            raise ValueError("require 1 <= k <= n and 0 <= c <= n")
        den = math.comb(n_runs, k)
        return 1.0 - math.comb(n_runs - c_ok, k) / den, math.comb(c_ok, k) / den

    for n_runs, k in ((8, 8), (16, 8), (16, 1)):
        p = 0.6
        outcomes = [pass_rates(n_runs, c, k) for c in range(n_runs + 1)]
        probs = [math.comb(n_runs, c) * (p**c) * ((1.0 - p) ** (n_runs - c)) for c in range(n_runs + 1)]
        any_ok, all_ok = [sum(w * v for w, v in zip(probs, col)) for col in zip(*outcomes)]
        assert math.isclose(any_ok, 1.0 - (1.0 - p) ** k) and math.isclose(all_ok, p**k)
        if k == 8:
            assert math.isclose(any_ok, 0.99934464) and math.isclose(all_ok, 0.01679616)

    try:
        pass_rates(7, 6, 8)
    except ValueError:
        pass
    else:
        raise AssertionError("pass_rates must reject n < k")

    polar = [pass_rates(8, c, 8) for c in [8] * 6 + [0] * 4]
    assert [sum(col) / 10.0 for col in zip(*polar)] == [0.6, 0.6]

    # 4) Exact two-sided McNemar p-values (Part 7 §5.4)
    def paired_exact(b: int, c: int) -> float:
        m = b + c
        return min(1.0, 2.0 * sum(math.comb(m, j) for j in range(min(b, c) + 1)) / (2**m))

    assert math.isclose(paired_exact(15, 0), 6.103515625e-5)
    assert math.isclose(paired_exact(115, 100), 0.3397005675342433)
    assert paired_exact(0, 0) == paired_exact(3, 3) == 1.0

    # 5) Fixed 64-slot occupancy & GLM-5 Eq. (5) open-interval / strict staleness / strict half-group boundaries
    assert math.isclose((63 * 1 + 20) / (64 * 20), 0.06484375)

    def glm5_calibrated(r: float, eps_lo: float, eps_hi: float) -> float:
        return r if (1.0 - eps_lo) < r < (1.0 + eps_hi) else 0.0

    assert [glm5_calibrated(r, 0.25, 0.125) for r in (0.5, 0.75, 0.875, 1.0, 1.125, 1.5)] == [0.0, 0.0, 0.875, 1.0, 0.0, 0.0]
    assert [w - 10 > 3 for w in (12, 13, 14)] == [False, False, True]
    assert [valid > 8 / 2 for valid in (3, 4, 5)] == [False, False, True]

    print("=== Part 7 §1.2, §2.3, §3.1-3.2, §5.1 & §5.4: Agentic Masks, Baseline, pass^k, McNemar & GLM-5 Bounds ===")
    print(f"  (R=0,b=0)->{adv_b0:.1f} | (R=0,b=0.5)->{adv_bpos:.1f} | all-zero KL d/dlogp={dkl_dlogp:.4f}")
    print("  pass@8=0.9993 vs pass^8=0.0168 (single p=0.6) vs polarized [0.6, 0.6] | McNemar p=6.10e-5 & 0.3397 | slot=6.48% | GLM-5 bounds PASS")


def verify_part2_pretrain_math() -> None:
    """Part 2 §4.3, §5.5 & §6.2: AdamW beta2 isolated-spike multiplier, rough GPU-h/MFU estimates, and Embedding Gradient Shrink."""
    # 1) AdamW beta2 half-life and zero-history isolated-spike multiplier (1 - beta1) / sqrt(1 - beta2)
    beta1 = 0.9
    hl_95 = math.log(0.5) / math.log(0.95)
    hl_999 = math.log(0.5) / math.log(0.999)
    spike_95 = (1.0 - beta1) / math.sqrt(1.0 - 0.95)
    spike_999 = (1.0 - beta1) / math.sqrt(1.0 - 0.999)
    assert abs(hl_95 - 13.5134073) < 1e-5 and abs(hl_999 - 692.80055) < 1e-4
    assert abs(spike_95 - 0.4472136) < 1e-5 and abs(spike_999 - 3.16227766) < 1e-5
    assert abs((spike_999 / spike_95) - math.sqrt(50.0)) < 1e-9

    # Counterexample showing zero-history multiplier is NOT a general upper bound:
    # steady prior grad 0.01 jumping 100x to 1.0 (bias correction ~1, eps=0)
    def step_after_100x_jump(b2: float) -> float:
        m = beta1 * 0.01 + (1.0 - beta1) * 1.0
        v = b2 * (0.01**2) + (1.0 - b2) * (1.0**2)
        return m / math.sqrt(v)

    jump_95 = step_after_100x_jump(0.95)
    jump_999 = step_after_100x_jump(0.999)
    assert abs(jump_95 - 0.48700039) < 1e-6 and jump_95 > spike_95
    assert abs(jump_999 - 3.28662305) < 1e-6 and jump_999 > spike_999

    # 2) Public 1B-token GPU-hours & rough whole-run implied utilization estimates (6 * N_act * D)
    h100_bf16_peak = 989e12   # FLOP/s (H100/H800 SXM5 dense BF16)
    h800_fp8_peak = 1979e12   # FLOP/s (H100/H800 SXM5 dense FP8)

    # Meta model card reports total training GPU-hours (30.84M), not stage-split -> cross-source rough estimate
    l3_flops = 6.0 * 405e9 * 15.6e12
    l3_gpu_h = 30.84e6
    l3_h_per_1b_est = l3_gpu_h / 15600.0
    l3_mfu_bf16_est = l3_flops / (l3_gpu_h * 3600.0 * h100_bf16_peak)

    # DeepSeek-V3 Table 1 splits pretrain (2.664M) from context ext & post-train; 6*N_act*D omits MTP/MLA -> rough estimate
    v3_flops = 6.0 * 37e9 * 14.8e12
    v3_gpu_h = 2.664e6
    v3_h_per_1b_est = v3_gpu_h / 14800.0
    v3_mfu_bf16_est = v3_flops / (v3_gpu_h * 3600.0 * h100_bf16_peak)
    v3_mfu_fp8_est = v3_flops / (v3_gpu_h * 3600.0 * h800_fp8_peak)

    assert abs(l3_flops - 3.7908e25) < 1e20
    assert abs(l3_h_per_1b_est - 1976.9230769) < 1e-3
    assert abs(l3_mfu_bf16_est * 100.0 - 34.524) < 0.05
    assert abs(v3_flops - 3.2856e24) < 1e19
    assert abs(v3_h_per_1b_est - 180.0) < 1e-9
    assert abs(v3_mfu_bf16_est * 100.0 - 34.642) < 0.05
    assert abs(v3_mfu_fp8_est * 100.0 - 17.312) < 0.05

    # 3) AdamW Embedding Gradient Shrink: constant-ratio cancellation vs global grad clip vs transient drop
    alpha = 0.1
    b1, b2 = 0.9, 0.95
    rng = random.Random(20261214)
    grads = [rng.gauss(0.2, 1.0) for _ in range(200)]

    m_raw = v_raw = m_shr = v_shr = 0.0
    for t, g in enumerate(grads, start=1):
        m_raw = b1 * m_raw + (1.0 - b1) * g
        v_raw = b2 * v_raw + (1.0 - b2) * (g * g)
        gs = alpha * g
        m_shr = b1 * m_shr + (1.0 - b1) * gs
        v_shr = b2 * v_shr + (1.0 - b2) * (gs * gs)
    step_raw = (m_raw / (1.0 - b1**200)) / math.sqrt(v_raw / (1.0 - b2**200))
    step_shr = (m_shr / (1.0 - b1**200)) / math.sqrt(v_shr / (1.0 - b2**200))
    # With eps=0, zero init, and constant alpha entering AdamW, alpha cancels from step 1 (ratio == 1.0)
    assert abs((step_shr / step_raw) - 1.0) < 1e-12

    # Separate embedding LR scales steady-state step by exact alpha
    assert abs(((alpha * step_raw) / step_raw) - alpha) < 1e-12

    # Global grad clip protection when ||g_emb||=10, ||g_rest||=1, max_norm=1.0
    g_emb_norm, g_rest_norm, max_norm = 10.0, 1.0, 1.0
    emb_sq_share_no_shrink = (g_emb_norm**2) / (g_emb_norm**2 + g_rest_norm**2)
    emb_sq_share_with_shrink = ((alpha * g_emb_norm) ** 2) / ((alpha * g_emb_norm) ** 2 + g_rest_norm**2)
    clip_no_shrink = min(1.0, max_norm / math.hypot(g_emb_norm, g_rest_norm))
    clip_with_shrink = min(1.0, max_norm / math.hypot(alpha * g_emb_norm, g_rest_norm))
    assert abs(emb_sq_share_no_shrink - (100.0 / 101.0)) < 1e-12
    assert abs(emb_sq_share_with_shrink - 0.5) < 1e-12
    assert abs(clip_no_shrink - 0.0995037) < 1e-5
    assert abs(clip_with_shrink - 0.7071068) < 1e-5

    # Mid-run sudden alpha drop (1.0 -> 0.1 at step 201 on steady unit grad) gives temporary step dip
    m_mid, v_mid = 1.0, 1.0  # steady state on g=1.0
    m_mid = b1 * m_mid + (1.0 - b1) * (alpha * 1.0)
    v_mid = b2 * v_mid + (1.0 - b2) * ((alpha * 1.0) ** 2)
    transient_step = m_mid / math.sqrt(v_mid)
    assert 0.85 < transient_step < 0.96  # dipped below 1.0 transiently

    # 4) RoPE vs RMSNorm commutativity (with and without per-channel gamma)
    x = [1.3, -0.7, 0.4, 2.1]
    thetas = [0.6, -1.1]
    eps = 1e-6

    def apply_rope(vec):
        out = []
        for i, th in enumerate(thetas):
            a, b = vec[2 * i], vec[2 * i + 1]
            c, s = math.cos(th), math.sin(th)
            out.extend([a * c - b * s, a * s + b * c])
        return out

    def rms_norm(vec, gamma=None):
        inv = 1.0 / math.sqrt(sum(v * v for v in vec) / len(vec) + eps)
        res = [v * inv for v in vec]
        return res if gamma is None else [r * g for r, g in zip(res, gamma)]

    diff_no_gamma = max(abs(a - b) for a, b in zip(apply_rope(rms_norm(x)), rms_norm(apply_rope(x))))
    gamma = [1.5, 0.5, 2.0, 0.8]
    diff_with_gamma = max(abs(a - b) for a, b in zip(apply_rope(rms_norm(x, gamma)), rms_norm(apply_rope(x), gamma)))
    assert diff_no_gamma < 1e-12 and diff_with_gamma > 0.1

    print("=== Part 2 §4.3, §5.5 & §6.2: Beta2 Spike, GPU-h/MFU Estimates, AdamW Shrink & QK-Norm/RoPE ===")
    print(f"  beta2=0.95 vs 0.999: half-life={hl_95:.2f} vs {hl_999:.1f} steps | isolated-spike multiplier={spike_95:.2f} vs {spike_999:.2f} (ratio={spike_999/spike_95:.2f}x; 0.01->1.0 jump={jump_95:.3f} vs {jump_999:.3f})")
    print(f"  Rough estimates — Llama 3 405B: {l3_h_per_1b_est:.1f} H100h/1B (cross-source BF16 est={l3_mfu_bf16_est*100:.1f}%) | V3: {v3_h_per_1b_est:.1f} H800h/1B (BF16 est={v3_mfu_bf16_est*100:.1f}%, FP8 est={v3_mfu_fp8_est*100:.1f}%)")
    print(f"  AdamW shrink ratio={step_shr/step_raw:.6f} (==1.0) | emb sq-norm share: {emb_sq_share_no_shrink*100:.2f}% -> {emb_sq_share_with_shrink*100:.1f}% | clip coeff: {clip_no_shrink:.4f} -> {clip_with_shrink:.4f}")
    print(f"  RoPE/RMSNorm diff: gamma=None -> {diff_no_gamma:.2e} | per-channel gamma -> {diff_with_gamma:.4f} -> PASS")


def verify_part3_midtraining_math() -> None:
    """Part 3 §2.1, §3.2, §4.2 & §4.3: probe cost, forward KL vs PPL, non-inferiority, RoPE/YaRN/Llama3.1/V3 groups & BF16 binade."""
    # 1) Probe rough 6ND ratio & Llama 3 40M formal annealing fraction & DeepSeek-V3 nominal positions/step
    cost_ratio = 405 * 15_600 / (8 * 40)
    assert cost_ratio == 19_743.75
    assert math.isclose(100.0 * 40e6 / 15.6e12, 0.0002564102564, rel_tol=1e-6)
    assert 1920 * 32768 == 480 * 131072 == 62_914_560

    assert 2000 * 62_914_560 == 125_829_120_000
    assert 480 * 131072**2 == 4 * 1920 * 32768**2

    # 2) Forward KL vs unchanged PPL: p_base=(0.6, 0.39, 0.01) -> p_cpt=(0.6, 0.01, 0.39), ground truth at idx 0
    p_base = (0.6, 0.39, 0.01)
    p_cpt = (0.6, 0.01, 0.39)
    assert math.isclose(-math.log(p_base[0]), -math.log(p_cpt[0]), abs_tol=1e-12)
    kl_fwd = sum(pb * math.log(pb / pc) for pb, pc in zip(p_base, p_cpt))
    assert math.isclose(kl_fwd, 0.38 * math.log(39.0), rel_tol=1e-12)

    # 3) One-sided 95% non-inferiority bounds (aligned with Part 8): margin = -1.0 pt
    z95 = 1.6448536269514722
    lb_small_se = [delta - z95 * se for delta, se in [(-3.8, 0.90), (-0.4, 0.80), (0.2, 0.80)]]
    assert [round(v, 3) for v in lb_small_se] == [-5.28, -1.716, -1.116]
    assert all(v < -1.0 for v in lb_small_se)
    lb_b_pass = -0.4 - z95 * 0.30
    lb_c_pass = 0.2 - z95 * 0.30
    assert math.isclose(round(lb_b_pass, 3), -0.893) and lb_b_pass >= -1.0
    assert math.isclose(round(lb_c_pass, 3), -0.293) and lb_c_pass >= -1.0

    assert lb_c_pass < 0  # Passes the -1 point margin only.

    # 4) RoPE / YaRN / Llama 3.1 / DeepSeek-V3 frequency pair groups
    def rope_groups(length: int, dim: int, base: float, fast: float, slow: float = 1.0) -> tuple[int, int, int]:
        turns = [length / (2.0 * math.pi * (base ** (i / dim))) for i in range(0, dim, 2)]
        return (
            sum(r >= fast for r in turns),
            sum(slow < r < fast for r in turns),
            sum(r <= slow for r in turns),
        )

    assert rope_groups(8192, 128, 10_000, 32) == (26, 24, 14)
    assert rope_groups(8192, 128, 500_000, 32) == (19, 16, 29)
    assert rope_groups(8192, 128, 500_000, 4) == (29, 6, 29)  # Meta Llama 3.1 scaled RoPE
    assert rope_groups(4096, 64, 10_000, 32) == (11, 12, 9)   # DeepSeek-V3 64-dim rotary subspace

    # DeepSeek-V3 official index-based ramp & m = 1 + 0.1 ln(40)
    def v3_ratio(i: int) -> float:
        def boundary(n_rot: float) -> float:
            return 32.0 * math.log(4096.0 / (2.0 * math.pi * n_rot)) / math.log(10_000.0)
        low, high = math.floor(boundary(32.0)), math.ceil(boundary(1.0))
        assert (low, high) == (10, 23)
        x = max(0.0, min((i - low) / (high - low), 1.0))
        return (1.0 - x) + x / 40.0

    ratios = [v3_ratio(i) for i in range(32)]
    assert ratios.count(1.0) == 11 and ratios.count(1.0 / 40.0) == 9
    # Same groups, different ramp weights. Compare zero-based pair 16.
    turns16 = 4096 / (2 * math.pi * 10000 ** (2 * 16 / 64))
    gamma16 = (turns16 - 1) / (32 - 1)
    assert math.isclose(gamma16 + (1 - gamma16) / 40, 0.198581026042514)
    assert math.isclose(ratios[16], 0.55)
    m_v3 = 1.0 + 0.1 * math.log(40.0)
    assert math.isclose(m_v3**2, 1.8738542070926265, abs_tol=1e-12)
    m_yarn32 = 1.0 + 0.1 * math.log(32.0)
    assert math.isclose(m_yarn32**2, 1.813260434039, rel_tol=1e-9)

    # 5) BF16 binade step at 32768 (7 explicit mantissa bits: 128 below, 256 above)
    assert (2 ** (14 - 7), 2 ** (15 - 7)) == (128, 256)

    print("=== Part 3 §2.1, §3.2, §4.2 & §4.3: Probe, Forward KL, Non-Inferiority, RoPE/YaRN/V3 & BF16 ===")
    print(f"  probe 1 arm=1/{cost_ratio:.2f} | V3 pos/step={1920*32768:,} | fwd KL(unchanged PPL)={kl_fwd:.4f}")
    print(f"  groups: YaRN(8K/500K)=19/16/29 | Llama3.1=29/6/29 | V3(4K/64d)=11/12/9 | V3 m^2={m_v3**2:.6f} -> PASS")


if __name__ == "__main__":
    verify_part1_data()
    verify_part2_pretrain_math()
    verify_part3_midtraining_math()
    verify_part8_signals()
    verify_part8_reference()
    verify_part8_non_inferiority()
    verify_part4_and_5()
    verify_part5_ipo_normalization()
    verify_part6_oracle_vs_selector()
    verify_part6_kl_and_aggregation()
    verify_part7_zero_reward_and_baseline()
