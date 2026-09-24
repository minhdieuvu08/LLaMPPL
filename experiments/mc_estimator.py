#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mc_estimator.py
===============

DRAFT -- awaiting GO. Long runs are gated behind --run; everything else is
estimation, a 1-minute sigma measurement, or the T=2 validation.

Estimates the exact bias identity at horizons enumeration cannot reach:

    KL(q_local || p_exact) = log E_q[e^S]  -  E_q[S]        S = sum_t log Z_t

The T=2 oracle gives this exactly but cannot go deeper (T=3 untruncated needs
log Z_3 at 32000^2 ~ 1e9 prefixes). The benchmark runs T=10/20/30, where the
bias compounds, so a sampling estimator is the only route.


WHY THE OBVIOUS ESTIMATOR DOES NOT WORK
---------------------------------------
Term 2 is a normalising constant. The naive importance-sampling estimator
A_hat = (1/M) sum_i e^{S_i} with S ~ N(mu, sigma^2) has

    rel.var(A_hat) = (e^{sigma^2} - 1) / M
    SE(log A_hat)  = sqrt((e^{sigma^2} - 1) / M)

and Var(S_T) grows ~linearly in T, so sigma^2 grows linearly and the required M
grows EXPONENTIALLY in T. At T=30 with sigma_step = 1.0 that is M ~ 1e15
samples, about 9 million years at 110 eval/s. The 60-minute budget (13,200
samples at T=30) supports the naive estimator only if sigma_step <= 0.404.

That is textbook importance-weight degeneracy -- and the fix is the method this
whole study is about. E_q[e^S] = Z is exactly the normalising constant SMC
estimates, and resampling keeps its relative variance growing ~linearly in T
rather than exponentially.

    To measure how biased local filtering is at long horizons, you need SMC.

llamppl already computes it: smc_standard resets every particle's weight to
logsumexp(W) - log N after each resampling, which accumulates log Z_hat. The
final logsumexp(weights) - log N is the estimate.


ESTIMATOR
---------
  Term 1  E_q[S]          plain MC. LocalFilter IS q_local (it samples the
                          locally renormalised proposal and never resamples),
                          so each particle's sum(log_masses) is one draw of S.
                          Cheap: SE = sigma_S / sqrt(M).

  Term 2  log E_q[e^S]    SMC normalising constant, R independent replicates.
                          Z_hat is unbiased for Z but log Z_hat is biased LOW
                          by Jensen, so we report BOTH log(mean Z_hat) and
                          mean(log Z_hat). A large gap between them means the
                          estimator has not converged -- a built-in diagnostic
                          rather than a silent failure.

VALIDATION
----------
--validate-t2 runs the estimator at T=2 and compares against the exact
full-vocabulary oracle values. Any estimator for T=30 that cannot reproduce
T=2 should not be believed at T=30.

RUN
---
  # feasibility arithmetic only -- loads no model:
  python experiments/mc_estimator.py --dry-run --sigma-step 0.5

  # measure sigma_step on the real benchmark prompt (~1 min):
  python experiments/mc_estimator.py --measure-sigma

  # gated:
  python experiments/mc_estimator.py --run --lengths 10 20 30
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from constrained_decoding_bias import (  # noqa: E402
    ConstraintModel, LocalFilter, MaskCache, DEFAULT_MODEL, DEFAULT_PROMPT,
)

import llamppl as llp  # noqa: E402
from llamppl import llama_cpp  # noqa: E402
from llamppl.util import logsumexp  # noqa: E402

# Exact T=2 full-vocabulary values from exact_oracle_ggml_t2.py, computed on the
# REAL ggml q4_0 weights -- the same model this estimator samples from, so the
# comparison carries no quantisation term.
#
# Known offset: the oracle leaves EOS in the legal set (can_follow returns True
# for the empty string), while MaskCache here masks it out when allow_eos=False.
# Measured q(EOS) = 2.06e-4, i.e. ~2e-4 nats on log Z_1. Negligible against these
# values, but it means agreement should be judged at ~1e-3, not exactly.
EXACT_T2 = {
    "The cat sat": 0.069993,
    "My name is Ann": 0.226981,
    "The extraordinar": 0.006226,
    "A quick bro": 0.023866,
}


# --------------------------------------------------------------------------- #
# Feasibility arithmetic
# --------------------------------------------------------------------------- #


def naive_is_requirement(sigma_step: float, T: int, target_se: float,
                         eval_rate: float) -> dict:
    """M and wall-clock for the NAIVE estimator. Included to show it fails."""
    sigma_T2 = (sigma_step**2) * T
    try:
        ex = math.exp(sigma_T2)
    except OverflowError:
        ex = float("inf")
    M = (ex - 1.0) / (target_se**2)
    secs = M * T / eval_rate
    return {"sigma_T": math.sqrt(sigma_T2), "exp_sigma2": ex,
            "M": M, "seconds": secs}


def smc_plan(T_list, particles: int, replicates: int, mc_runs: int,
             eval_rate: float, n_ctx: int, kv_bytes_per_token: int) -> dict:
    """Cost and memory for the SMC-based plan."""
    per_T = {}
    total = 0
    for T in T_list:
        term2 = replicates * particles * T
        term1 = mc_runs * particles * T
        per_T[T] = {"term1_evals": term1, "term2_evals": term2,
                    "evals": term1 + term2,
                    "term1_samples": mc_runs * particles,
                    "seconds": (term1 + term2) / eval_rate}
        total += term1 + term2
    # Peak memory: one llama context (freed per run) + mmapped weights.
    kv = n_ctx * kv_bytes_per_token
    return {"per_T": per_T, "total_evals": total,
            "total_seconds": total / eval_rate,
            "kv_bytes": kv, "peak_gb": (kv + 0.8e9) / 1e9,
            "max_K": max(T_list) * particles}


# --------------------------------------------------------------------------- #
# Estimators
# --------------------------------------------------------------------------- #


def sample_S(prompt: str, T: int, particles: int, masks, seed: int) -> np.ndarray:
    """Draws of S ~ q_local, via LocalFilter (which never resamples)."""
    np.random.seed(seed)
    model = LocalFilter(prompt, T, masks)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            out = llp.smc_standard(model, particles, 0.5)
        return np.array([float(np.sum(p.log_masses)) for p in out],
                        dtype=np.float64)
    finally:
        try:
            llama_cpp.llama_free(model.llama.ctx)
        except Exception:
            pass


def smc_log_Z(prompt: str, T: int, particles: int, masks, seed: int,
              ess_threshold: float) -> float:
    """One SMC estimate of log Z = log E_q[e^S].

    smc_standard folds the running normaliser into the particle weights at each
    resampling, so logsumexp(final weights) - log N is the standard SMC
    normalising-constant estimator.
    """
    np.random.seed(seed)
    model = ConstraintModel(prompt, T, masks)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            out = llp.smc_standard(model, particles, ess_threshold)
        W = np.array([p.weight for p in out], dtype=np.float64)
        if not np.any(np.isfinite(W)):
            return float("nan")
        return float(logsumexp(W) - np.log(len(W)))
    finally:
        try:
            llama_cpp.llama_free(model.llama.ctx)
        except Exception:
            pass


def estimate_kl(prompt: str, T: int, args, masks) -> dict:
    t0 = time.perf_counter()

    # -- Term 1: E_q[S] by plain MC ------------------------------------------
    S_draws = []
    for r in range(args.mc_runs):
        S_draws.append(sample_S(prompt, T, args.particles, masks,
                                args.seed + 7919 * r))
    S = np.concatenate(S_draws)
    mean_S = float(np.mean(S))
    sd_S = float(np.std(S, ddof=1)) if S.size > 1 else float("nan")
    se_mean_S = sd_S / math.sqrt(S.size) if S.size > 1 else float("nan")
    sigma_step = sd_S / math.sqrt(T) if T else float("nan")

    # -- Term 2: log Z by SMC -------------------------------------------------
    logZ = np.array(
        [smc_log_Z(prompt, T, args.particles, masks,
                   args.seed + 104729 * r, args.ess_threshold)
         for r in range(args.replicates)],
        dtype=np.float64,
    )
    ok = np.isfinite(logZ)
    logZ = logZ[ok]
    # Z_hat is unbiased for Z; log Z_hat is biased low. Report both.
    log_mean_Z = float(logsumexp(logZ) - np.log(logZ.size)) if logZ.size else float("nan")
    mean_log_Z = float(np.mean(logZ)) if logZ.size else float("nan")
    sd_log_Z = float(np.std(logZ, ddof=1)) if logZ.size > 1 else float("nan")

    kl_primary = log_mean_Z - mean_S
    kl_conservative = mean_log_Z - mean_S

    return {
        "prompt": prompt, "T": T,
        "n_S_samples": int(S.size),
        "mean_S": mean_S, "sd_S": sd_S, "se_mean_S": se_mean_S,
        "sigma_step": sigma_step,
        "n_replicates": int(logZ.size),
        "log_mean_Z": log_mean_Z, "mean_log_Z": mean_log_Z,
        "sd_log_Z": sd_log_Z,
        "jensen_gap": log_mean_Z - mean_log_Z,
        "kl_primary": kl_primary,
        "kl_conservative": kl_conservative,
        # If the two log Z estimates disagree materially the SMC estimator has
        # not converged and neither KL should be quoted.
        "converged": bool(np.isfinite(sd_log_Z) and (log_mean_Z - mean_log_Z) < 0.5),
        "wall_s": time.perf_counter() - t0,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Monte Carlo / SMC estimator of the exact bias identity.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model-path", default=DEFAULT_MODEL)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--lengths", type=int, nargs="+", default=[10, 20, 30])
    p.add_argument("--particles", type=int, default=64)
    p.add_argument("--replicates", type=int, default=40,
                   help="Independent SMC runs for the log Z term.")
    p.add_argument("--mc-runs", type=int, default=19,
                   help="LocalFilter runs for the E_q[S] term; each yields "
                        "--particles independent draws of S.")
    p.add_argument("--ess-threshold", type=float, default=0.5)
    p.add_argument("--n-ctx", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-rate", type=float, default=95.0,
                   help="Forward passes/s. 110 measured at small K, derated "
                        "for the flat-cache attention penalty at K=N*T.")
    p.add_argument("--target-se", type=float, default=0.10)
    p.add_argument("--sigma-step", type=float, default=0.5,
                   help="Assumed per-step sd of log Z, for --dry-run.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the feasibility arithmetic and exit.")
    p.add_argument("--measure-sigma", action="store_true",
                   help="Measure sigma_step on the real prompt (~1 min).")
    p.add_argument("--validate-t2", action="store_true",
                   help="Check the estimator against the exact T=2 oracle.")
    p.add_argument("--run", action="store_true",
                   help="GATE: actually run the long estimation.")
    p.add_argument("--output-dir",
                   default=str(Path(__file__).resolve().parent / "results_json"))
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.dry_run:
        print("=" * 78)
        print("NAIVE IS ESTIMATOR -- why it is not usable")
        print("=" * 78)
        print(f"  assumed sigma_step = {args.sigma_step}, target SE = {args.target_se}")
        print(f"{'T':>5} {'sigma_T':>9} {'e^sigma^2':>13} {'M':>14} {'wall':>16}")
        for T in args.lengths:
            r = naive_is_requirement(args.sigma_step, T, args.target_se,
                                     args.eval_rate)
            s = r["seconds"]
            w = (f"{s/60:.1f} min" if s < 3600 else
                 f"{s/3600:.1f} h" if s < 86400 * 365 else
                 f"{s/3600/24/365:.3g} yr")
            print(f"{T:>5} {r['sigma_T']:>9.2f} {r['exp_sigma2']:>13.3g} "
                  f"{r['M']:>14.3g} {w:>16}")
        print()
        print("=" * 78)
        print("SMC PLAN -- the estimator that survives")
        print("=" * 78)
        kvb = llp.LLaMAConfig.kv_bytes_per_token()
        plan = smc_plan(args.lengths, args.particles, args.replicates,
                        args.mc_runs, args.eval_rate, args.n_ctx, kvb)
        print(f"  particles={args.particles}  replicates={args.replicates}  "
              f"mc_runs={args.mc_runs}  n_ctx={args.n_ctx}")
        print(f"{'T':>5} {'term1 ev':>10} {'term2 ev':>10} {'total':>10} {'min':>8}")
        for T, d in plan["per_T"].items():
            print(f"{T:>5} {d['term1_evals']:>10,} {d['term2_evals']:>10,} "
                  f"{d['evals']:>10,} {d['seconds']/60:>8.1f}")
        print(f"  TOTAL: {plan['total_evals']:,} evals, "
              f"{plan['total_seconds']/60:.1f} min")
        print(f"  peak KV  : {plan['kv_bytes']/1e9:.3f} GB "
              f"(one context, freed per run)")
        print(f"  peak RSS : ~{plan['peak_gb']:.2f} GB  (KV + mmapped weights)")
        print(f"  max flat-cache K = N*T = {plan['max_K']:,} "
              f"-> attention overhead "
              f"{180224*plan['max_K']/2.39e9*100:.0f}% of matmul")
        print()
        print("  Budget: 60 min / 10 GB. "
              f"{'WITHIN' if plan['total_seconds'] < 3600 and plan['peak_gb'] < 10 else 'EXCEEDS'}")
        return 0

    llp.LLaMAConfig.set_model_path(args.model_path)
    llp.LLaMAConfig.set_n_ctx(args.n_ctx)

    warm = ConstraintModel(args.prompt, 1, MaskCache([], False))
    vocab_strs = [str(t) for t in warm.vocab()]
    try:
        llama_cpp.llama_free(warm.llama.ctx)
    except Exception:
        pass
    del warm
    masks = MaskCache(vocab_strs, False)

    if args.measure_sigma:
        T = max(args.lengths)
        print(f"measuring sigma_step at T={T} on {args.prompt!r} ...")
        S = sample_S(args.prompt, T, args.particles, masks, args.seed)
        sd = float(np.std(S, ddof=1))
        sig = sd / math.sqrt(T)
        print(f"  n={S.size}  mean S={np.mean(S):.4f}  sd S={sd:.4f}")
        print(f"  => sigma_step ~ {sig:.4f}")
        r = naive_is_requirement(sig, T, args.target_se, args.eval_rate)
        print(f"  naive IS would need M={r['M']:.3g} "
              f"({r['seconds']/3600:.3g} h). "
              f"{'feasible' if r['seconds'] < 3600 else 'INFEASIBLE -> use SMC'}")
        return 0

    if not (args.run or args.validate_t2):
        print("Refusing to run the long estimation without --run. "
              "Use --dry-run for the arithmetic or --measure-sigma first.",
              file=sys.stderr)
        return 2

    lengths = [2] if args.validate_t2 else args.lengths
    records = []
    for T in lengths:
        rec = estimate_kl(args.prompt, T, args, masks)
        records.append(rec)
        print(f"T={T:>3}  KL={rec['kl_primary']:.6f} "
              f"(conservative {rec['kl_conservative']:.6f})  "
              f"E_q[S]={rec['mean_S']:.4f}+-{rec['se_mean_S']:.4f}  "
              f"sigma_step={rec['sigma_step']:.4f}  "
              f"jensen gap={rec['jensen_gap']:.4f}  "
              f"converged={rec['converged']}  {rec['wall_s']:.0f}s")
        if args.validate_t2 and args.prompt in EXACT_T2:
            exact = EXACT_T2[args.prompt]
            print(f"      exact T=2 = {exact:.6f}   "
                  f"error = {rec['kl_primary'] - exact:+.6f}")

    out = Path(args.output_dir) / "mc_estimator_results.json"
    out.write_text(json.dumps({"args": vars(args), "records": records}, indent=2))
    print(f"\nJSON -> {out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
