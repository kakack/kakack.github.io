#!/usr/bin/env python3
"""Verify numerical checks across Parts 5, 6, 7, and 8 (Python >= 3.10 stdlib only).

Usage (from repository root):
  python3 scripts/verify_series_math.py
"""
from __future__ import annotations

import math
import random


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
    """Item 3 (Part 5 §4.1): TRL v0.16.1 IPO length normalization before squaring vs broken post-square."""
    len_w, len_l = 2, 4
    pi_w, pi_l = -3.0, -4.0
    ref_w, ref_l = -2.0, -2.5
    beta = 1.0

    # Correct TRL v0.16.1 order: average log-probs per completion first, then relative diff, then square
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

    print("=== Item 3 (Part 5 §4.1): TRL v0.16.1 IPO Length Normalization ===")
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


def verify_part7_zero_reward_and_baseline() -> None:
    """Item 5 (Part 7 §2.2): R=0 with b=0 vs b>0, and GRPO all-zero group with KL."""
    adv_b0 = 0.0 - 0.0
    adv_bpos = 0.0 - 0.5
    assert adv_b0 == 0.0 and adv_bpos == -0.5

    # GRPO all-zero rewards: reward advantage is zero, but KL term still yields non-zero gradient when logp != logp_ref
    rewards = [0.0, 0.0, 0.0, 0.0]
    mean_r = sum(rewards) / len(rewards)
    adv_grpo = [r - mean_r for r in rewards]
    assert all(a == 0.0 for a in adv_grpo)
    # KL estimator u - log u - 1 where u = exp(logp_ref - logp); d(KL)/d(logp) = 1 - u != 0 when logp != logp_ref
    logp, logp_ref = -1.2, -0.8
    u = math.exp(logp_ref - logp)
    dkl_dlogp = 1.0 - u
    assert abs(dkl_dlogp) > 0.1
    print("=== Item 5 (Part 7 §2.2): R=0, Baseline b, and All-Zero GRPO with KL ===")
    print(f"  (R=0,b=0) -> adv={adv_b0:.1f} | (R=0,b=0.5) -> adv={adv_bpos:.1f} | all-zero GRPO d(KL)/d(logp)={dkl_dlogp:.4f} != 0 -> PASS")


if __name__ == "__main__":
    verify_part8_non_inferiority()
    verify_part5_ipo_normalization()
    verify_part6_oracle_vs_selector()
    verify_part7_zero_reward_and_baseline()
