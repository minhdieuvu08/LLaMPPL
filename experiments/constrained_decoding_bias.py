#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
constrained_decoding_bias.py
============================

Head-to-head: does *local* constrained decoding sample from the right
distribution?

    Arm A  "LocalFilter"  -- mask illegal tokens, renormalize, sample. Discard
                             the importance weight (`self.weight = 0.0`). This
                             is what constrained decoding bolted onto a standard
                             engine (Ollama + logit_bias / grammar) actually does.

    Arm B  "SMC"          -- identical proposal, but KEEP the importance weight
                             and let `smc_standard` resample. This targets the
                             true constrained posterior p(x | constraint).

Both arms use the exact same constraint and the exact same proposal, so the ONLY
difference is whether the importance weight survives. Any gap between them is
purely the bias of local filtering.

Why a gap exists
----------------
With the locally-optimal proposal q_t(x) = p(x | prefix) restricted to legal
tokens and renormalized, the per-step importance weight collapses to a constant:

    log w_t = log p(x_t) - log q_t(x_t)
            = [logits[x] - LSE(all)] - [logits[x] - LSE(legal)]
            = LSE(legal) - LSE(all)
            = log Z_t                      <- log surviving probability mass

log Z_t does not depend on which token was drawn. It measures how much
probability mass the constraint destroyed at step t -- i.e. how cornered this
particle is. Arm B resamples toward particles with high cumulative log Z; Arm A
throws that signal away and wanders into low-mass "trap" states, from which
every legal continuation is improbable under the base model.

Metrics
-------
  mean nats/token   mean log p(x_t | x_<t) of the EMITTED tokens under the
                    UNCONSTRAINED base model. "How natural is this text?"
                    Higher (less negative) is better.
  trap rate         fraction of steps where log Z_t < --trap-threshold, i.e.
                    the constraint left almost no probability mass.
  mean log Z        mean surviving log mass per step.
  ESS               effective sample size of the final particle population.

Outputs
-------
  results_csv/constrained_decoding_results.csv   one row per (arm, length, repeat)
  @@BENCHMARK_JSON@@ marker lines           for benchmark_llm_engines.py
  figures/archive/constrained_decoding_bias.png  optional (--chart)

Run
---
  ~/Projects/llamppl/llamppl_env/bin/python \
      ~/Projects/llamppl/experiments/constrained_decoding_bias.py \
      --lengths 10 20 30 --particles 8 --repeats 3
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import llamppl as llp
from llamppl import llama_cpp
from llamppl.util import lognormalize, logsumexp

MARKER = "@@BENCHMARK_JSON@@"

DEFAULT_MODEL = str(Path.home() / "Projects/llamppl/models/tinyllama-1.1b-chat-q4_0.bin")
DEFAULT_PROMPT = "Explain Instance Segmentation in Computer Vision to a 5-year-old:"

ARM_LOCAL = "LocalFilter"
ARM_SMC = "SMC"

# Categorical slots 1 and 2 of the CVD-validated palette.
ARM_COLOR = {ARM_SMC: "#2a78d6", ARM_LOCAL: "#eb6834"}


# --------------------------------------------------------------------------- #
# The constraint -- verbatim from examples/constraints.py
#
# Defined in constraint.py and imported here rather than restated. The exact
# oracle runs in a separate venv without llamppl, so a shared dependency-free
# module is the only way both can use ONE definition; a copy would let the
# oracle silently become ground truth for a different constraint.
# Re-exported so existing `from constrained_decoding_bias import can_follow`
# callers keep working.
# --------------------------------------------------------------------------- #

from constraint import can_follow, state_key  # noqa: E402,F401


class MaskCache:
    """Cache of legality masks (0.0 legal / -inf illegal), keyed by state_key."""

    def __init__(self, vocab_strs, allow_eos: bool):
        self.vocab_strs = vocab_strs
        self.allow_eos = allow_eos
        self._cache: dict[int, np.ndarray] = {}
        self.builds = 0

    def __deepcopy__(self, memo):
        """Share one cache across every particle.

        smc_standard deep-copies the model per particle and again on every
        resample. Without this, each particle carries a private copy of the 32k
        vocabulary and its mask arrays, so the cache never hits and the copying
        itself dominates the runtime. The cache is pure derived data, so sharing
        it is safe and is the difference between seconds and minutes.
        """
        return self

    def get(self, s: str) -> np.ndarray:
        key = state_key(s)
        mask = self._cache.get(key)
        if mask is None:
            self.builds += 1
            mask = np.array(
                [0.0 if can_follow(s, v) else -np.inf for v in self.vocab_strs],
                dtype=np.float64,
            )
            if not self.allow_eos:
                # Force every sequence to the target length so that nats/token is
                # compared over equal amounts of work in both arms.
                mask[llp.EOS] = -np.inf
            self._cache[key] = mask
        return mask


# --------------------------------------------------------------------------- #
# Arm B -- the correct model
# --------------------------------------------------------------------------- #


class ConstraintModel(llp.Model):
    """Constrained generation with a locally-optimal proposal, properly weighted.

    Identical in structure to examples/constraints.py, except that generation
    stops at a fixed token count instead of at a sentence boundary, so the two
    arms are compared over equal-length sequences.
    """

    def __init__(self, prompt: str, target_len: int, masks: MaskCache):
        super().__init__()
        self.context = self.new_context(prompt)
        self.target_len = target_len
        self.masks = masks

        # Per-step instrumentation
        self.base_logprobs: list[float] = []  # log p(x_t) under the UNCONSTRAINED model
        self.log_masses: list[float] = []  # log Z_t, surviving mass
        self.eff_branching: list[float] = []  # exp(H(q_t)), effective #choices
        self.legal_counts: list[int] = []  # |{x : mask(x) == 0}|
        self.n = 0
        # A *hard* dead end: log Z_t = -inf, i.e. the constraint left literally
        # no legal token. Under `word length <= 5` this is unreachable -- there
        # is always punctuation or whitespace -- which is why it reads 0 in every
        # result to date. It is kept as an honest floor, not as the metric; see
        # dead_end_stats() for the graded notions that actually fire.
        self.hard_dead_end = False

    # -- the step ----------------------------------------------------------- #

    def step(self):
        logits = self.context.logits()  # raw logits, does not advance the context
        base_lp = lognormalize(logits)  # log p(. | prefix), unconstrained

        mask = self.masks.get(self.s)
        legal_lp = base_lp + mask
        log_Z = logsumexp(legal_lp)  # == the importance weight increment

        if not np.isfinite(log_Z):
            # No legal continuation at all -- a true dead end.
            self.hard_dead_end = True
            self.condition(False)
            return

        q_logprobs = legal_lp - log_Z

        # Effective branching factor: exp of the entropy of the renormalized
        # legal distribution. This answers a question log Z cannot -- "how many
        # continuations does this particle actually have?" A state can destroy
        # little mass (log Z near 0) while still offering only one real choice,
        # and vice versa. Being cornered is the conjunction of the two, so we
        # record both and let dead_end_stats() combine them.
        finite = np.isfinite(q_logprobs)
        qlp = q_logprobs[finite]
        with np.errstate(over="ignore", under="ignore"):
            entropy = -float(np.sum(np.exp(qlp) * qlp))
        b_eff = float(np.exp(entropy))
        n_legal = int(finite.sum())

        prev_s = self.s

        # sample() scores log p(x) - log q(x), which equals log_Z. Arm A wipes it.
        token = self.sample(
            llp.Transformer(self.context), proposal=llp.TokenCategorical(q_logprobs)
        )

        # Redundant given the mask, but kept for fidelity with constraints.py.
        self.condition(can_follow(prev_s, token))
        if self.finished:
            return

        self.base_logprobs.append(float(base_lp[token.token_id]))
        self.log_masses.append(float(log_Z))
        self.eff_branching.append(b_eff)
        self.legal_counts.append(n_legal)
        self.s += token
        self.n += 1

        if self.n >= self.target_len:
            self.finish()


# --------------------------------------------------------------------------- #
# Arm A -- the Ollama-style ablation
# --------------------------------------------------------------------------- #


class LocalFilter(ConstraintModel):
    """Mask, renormalize, sample -- and forget that it cost anything.

    Zeroing the weight after every step is the whole ablation. All particles then
    carry identical weight, so smc_standard's ESS never drops below threshold,
    resampling never fires, and the run degenerates into N independent draws from
    the locally-filtered distribution -- exactly what an engine that only exposes
    logit masking can do.
    """

    def step(self):
        super().step()
        if not self.hard_dead_end and not np.isinf(self.weight):
            self.weight = 0.0


# --------------------------------------------------------------------------- #
# Running one condition
# --------------------------------------------------------------------------- #


def dead_end_stats(
    log_masses: list[float],
    eff_branching: list[float],
    *,
    trap_threshold: float,
    window: int,
    starve_threshold: float,
) -> dict:
    """Graded dead-end metrics for one particle.

    The original `dead_ends` counter fired only on log Z = -inf, which under this
    constraint never happens (there is always punctuation), so it read 0 in all
    180 runs and carried no information. "Cornered" is not a binary property of
    a single step; these four quantities decompose it:

      sustained_trap_rate  fraction of steps inside a maximal run of >= `window`
                           consecutive steps with log Z < trap_threshold. This is
                           the operative dead-end notion: a single low-mass step
                           is recoverable -- the model steps around it next token
                           -- whereas `window` in a row means the particle is in
                           a region the base model does not want to be in and
                           cannot leave. Local filtering has no mechanism to
                           escape; SMC resamples away from it.
      starved_rate         fraction of steps whose effective branching factor
                           exp(H(q_t)) is below `starve_threshold`, i.e. the
                           particle had fewer than that many real choices.
      min_log_mass         the deepest corner reached over the sequence.
      terminal_trap        1.0 if the particle *ended* below trap_threshold --
                           it never got out.

    `window` and `starve_threshold` are reported alongside the numbers because
    both are tunable and neither is canonical.
    """
    n = len(log_masses)
    if n == 0:
        return {
            "sustained_trap_rate": float("nan"),
            "starved_rate": float("nan"),
            "min_log_mass": float("nan"),
            "terminal_trap": float("nan"),
            "mean_eff_branching": float("nan"),
            "median_legal": float("nan"),
        }

    is_trap = [z < trap_threshold for z in log_masses]

    # Steps belonging to a maximal run of >= window consecutive traps.
    sustained = 0
    i = 0
    while i < n:
        if not is_trap[i]:
            i += 1
            continue
        j = i
        while j < n and is_trap[j]:
            j += 1
        run = j - i
        if run >= window:
            sustained += run
        i = j

    starved = sum(1 for b in eff_branching if np.isfinite(b) and b < starve_threshold)

    return {
        "sustained_trap_rate": sustained / n,
        "starved_rate": (starved / len(eff_branching)) if eff_branching else float("nan"),
        "min_log_mass": float(min(log_masses)),
        "terminal_trap": 1.0 if is_trap[-1] else 0.0,
        "mean_eff_branching": (
            float(statistics.fmean(eff_branching)) if eff_branching else float("nan")
        ),
    }


def effective_sample_size(weights: np.ndarray) -> float:
    finite = weights[np.isfinite(weights)]
    if finite.size == 0:
        return 0.0
    logw = lognormalize(weights)
    with np.errstate(over="ignore"):
        return float(np.exp(-logsumexp(2.0 * logw)))


def normalized_weights(weights: np.ndarray) -> np.ndarray:
    """Posterior weights; falls back to uniform if the population died."""
    if not np.any(np.isfinite(weights)):
        return np.full(len(weights), 1.0 / len(weights))
    w = np.exp(lognormalize(weights))
    total = w.sum()
    return w / total if total > 0 else np.full(len(weights), 1.0 / len(weights))


def cell_rng_seed(seed: int, target_len: int) -> int:
    """Actual RNG seed for one cell. Both arms of a cell get the same value.

    `seed` is the replicate seed and is the pairing key: the paired tests in
    summarize() difference the two arms within a (prompt_id, seed, target_len)
    triple. It is mixed with the length so that different lengths are not
    replaying the identical random stream.
    """
    return (seed * 1_000_003 + target_len * 10_007) % (2**31 - 1)


def run_condition(
    arm: str,
    target_len: int,
    repeat: int,
    seed: int,
    prompt_id: str,
    args: argparse.Namespace,
    masks: MaskCache,
) -> dict:
    """One (arm, length, seed) cell. Returns a record dict."""
    # Both arms of a cell start from the same RNG state, so the design is paired
    # on (prompt_id, seed, target_len). Note that common-random-number coupling
    # between the arms breaks as soon as their trajectories diverge -- the
    # pairing unit is the cell, not a coupled sample path. summarize() relies on
    # the former only.
    rng_seed = cell_rng_seed(seed, target_len)
    np.random.seed(rng_seed)

    cls = LocalFilter if arm == ARM_LOCAL else ConstraintModel
    model = cls(args.prompt, target_len, masks)

    try:
        start = time.perf_counter()
        # smc_standard prints a per-token trace whose cost grows with sequence
        # length; it is debug output, not inference work.
        with contextlib.redirect_stdout(io.StringIO()):
            particles = llp.smc_standard(model, args.particles, args.ess_threshold)
        wall = time.perf_counter() - start

        weights = np.array([p.weight for p in particles], dtype=np.float64)
        w = normalized_weights(weights)
        ess = effective_sample_size(weights)

        # Posterior-weighted statistics. Arm A's weights are all equal by
        # construction, so this reduces to a plain mean there.
        def wmean(values) -> float:
            vals = np.array(values, dtype=np.float64)
            ok = np.isfinite(vals)
            if not np.any(ok):
                return float("nan")
            return float(np.sum(vals[ok] * w[ok]) / np.sum(w[ok]))

        per_particle_nats = [
            (statistics.fmean(p.base_logprobs) if p.base_logprobs else float("nan"))
            for p in particles
        ]
        per_particle_mass = [
            (statistics.fmean(p.log_masses) if p.log_masses else float("nan"))
            for p in particles
        ]
        per_particle_trap = [
            (
                sum(1 for z in p.log_masses if z < args.trap_threshold)
                / len(p.log_masses)
                if p.log_masses
                else float("nan")
            )
            for p in particles
        ]

        # Graded dead-end metrics, one dict per particle, then posterior-weighted
        # exactly like every other statistic here.
        per_particle_de = [
            dead_end_stats(
                p.log_masses,
                p.eff_branching,
                trap_threshold=args.trap_threshold,
                window=args.dead_end_window,
                starve_threshold=args.starve_threshold,
            )
            for p in particles
        ]
        all_legal = [c for p in particles for c in p.legal_counts]

        lengths = [p.n for p in particles]
        best = int(np.argmax(w))

        return {
            "arm": arm,
            "prompt_id": prompt_id,
            "seed": seed,
            "rng_seed": rng_seed,
            "target_len": target_len,
            "repeat": repeat,
            "particles": args.particles,
            "mean_nats_per_token": wmean(per_particle_nats),
            "mean_log_surviving_mass": wmean(per_particle_mass),
            "trap_rate": wmean(per_particle_trap),
            "ess": ess,
            "ess_fraction": ess / args.particles if args.particles else float("nan"),
            # -- dead ends, graded (see dead_end_stats) ---------------------- #
            "hard_dead_ends": sum(1 for p in particles if p.hard_dead_end),
            "sustained_trap_rate": wmean(
                [d["sustained_trap_rate"] for d in per_particle_de]
            ),
            "starved_rate": wmean([d["starved_rate"] for d in per_particle_de]),
            "terminal_trap_rate": wmean(
                [d["terminal_trap"] for d in per_particle_de]
            ),
            "min_log_surviving_mass": wmean(
                [d["min_log_mass"] for d in per_particle_de]
            ),
            "mean_eff_branching": wmean(
                [d["mean_eff_branching"] for d in per_particle_de]
            ),
            "median_legal_tokens": (
                float(statistics.median(all_legal)) if all_legal else float("nan")
            ),
            "dead_end_window": args.dead_end_window,
            "starve_threshold": args.starve_threshold,
            "mean_tokens": float(np.mean(lengths)) if lengths else 0.0,
            "mask_builds": masks.builds,
            "wall_time_s": wall,
            "tokens_per_s": (sum(lengths) / wall) if wall > 0 else float("nan"),
            "sample_text": str(particles[best])[: args.text_chars],
        }
    finally:
        # Every particle shares one llama context (ActiveLLaMA.__deepcopy__
        # returns self), and llama_free is otherwise only reachable via reset().
        # Without this each condition leaks a full KV allocation -- n_ctx *
        # LLaMAConfig.kv_bytes_per_token(), i.e. 738 MB at n_ctx=4096 with
        # f16_kv. At --repeats 30 that is 181 contexts and ~134 GB, which OOMs a
        # 48 GB machine long before the sweep finishes. Same fix as
        # bridge_generation.py:388.
        try:
            llama_cpp.llama_free(model.llama.ctx)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Statistics
#
# scipy is not installed in llamppl_env, so the signed-rank test is implemented
# here rather than imported. Both routines are deterministic given --boot-seed.
# --------------------------------------------------------------------------- #


def bootstrap_ci(
    values, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 12345
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of `values`."""
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if vals.size == 0:
        return (float("nan"), float("nan"))
    if vals.size == 1:
        return (float(vals[0]), float(vals[0]))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, vals.size, size=(n_boot, vals.size))
    means = vals[draws].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (float(lo), float(hi))


def paired_bootstrap_ci(
    deltas, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 12345
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean per-seed delta.

    Resamples the *pairs*, which is what makes this paired: the correlation
    between arms within a cell is preserved in every resample, so the CI is on
    the difference rather than on two independent marginals.
    """
    return bootstrap_ci(deltas, n_boot=n_boot, alpha=alpha, seed=seed)


def wilcoxon_signed_rank(deltas) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank test. Returns (W, p).

    Normal approximation with tie and continuity correction; zeros are dropped
    (Wilcoxon's original handling). Exact for our purposes at n >= 30, which is
    the regime this script now targets -- below about n = 10 the approximation
    is unreliable and the p-value should not be quoted.
    """
    d = np.asarray([x for x in deltas if np.isfinite(x)], dtype=np.float64)
    d = d[d != 0.0]
    n = d.size
    if n < 1:
        return (float("nan"), float("nan"))

    order = np.argsort(np.abs(d), kind="mergesort")
    absd = np.abs(d)[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    tie_correction = 0.0
    while i < n:
        j = i
        while j + 1 < n and absd[j + 1] == absd[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0  # average of ranks i+1 .. j+1
        ranks[i : j + 1] = avg_rank
        t = j - i + 1
        if t > 1:
            tie_correction += t**3 - t
        i = j + 1

    signs = np.sign(d)[order]
    w_plus = float(ranks[signs > 0].sum())
    w_minus = float(ranks[signs < 0].sum())
    w = min(w_plus, w_minus)

    mu = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_correction / 48.0
    if var <= 0:
        return (w, float("nan"))
    z = (w - mu + 0.5) / np.sqrt(var)  # continuity correction toward the mean
    # Two-sided normal tail, via erfc -- no scipy needed.
    import math

    p = math.erfc(abs(z) / math.sqrt(2.0))
    return (w, float(min(1.0, p)))


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

CSV_FIELDS = [
    "arm",
    "prompt_id",
    "seed",
    "rng_seed",
    "target_len",
    "repeat",
    "particles",
    "mean_nats_per_token",
    "mean_log_surviving_mass",
    "trap_rate",
    "ess",
    "ess_fraction",
    "hard_dead_ends",
    "sustained_trap_rate",
    "starved_rate",
    "terminal_trap_rate",
    "min_log_surviving_mass",
    "mean_eff_branching",
    "median_legal_tokens",
    "dead_end_window",
    "starve_threshold",
    "mean_tokens",
    "wall_time_s",
    "tokens_per_s",
    "sample_text",
    # -- provenance (constant within a run, but a CSV should stand alone) --- #
    "git_sha",
    "model_file",
    "model_sha256",
    "n_ctx",
    "f16_kv",
    "kv_bytes_per_token",
    "ess_threshold",
    "trap_threshold",
    "base_seed",
    "n_boot",
    "boot_seed",
    "host",
    "platform",
    "python",
    "numpy",
]


def write_csv(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = dict(record)
            for key, value in row.items():
                if isinstance(value, float):
                    row[key] = round(value, 5)
            writer.writerow(row)


def summarize(
    records: list[dict],
    lengths: list[int],
    n_boot: int = 10_000,
    boot_seed: int = 12345,
) -> list[dict]:
    """Collapse seeds -> one row per (arm, length), plus the paired Arm B - Arm A gap.

    Marginal CIs are reported per arm, but the inferential claim is the *paired*
    one: for each (prompt_id, seed, target_len) cell we difference the two arms
    and bootstrap / signed-rank that vector of deltas. Two overlapping marginal
    CIs routinely understate a paired effect, so the gap CI is the number to
    read, and the one print_report() flags for significance.
    """
    summary = []
    for length in lengths:
        entry = {"target_len": length}
        for arm in (ARM_LOCAL, ARM_SMC):
            cells = [
                r
                for r in records
                if r["arm"] == arm
                and r["target_len"] == length
                and not np.isnan(r["mean_nats_per_token"])
            ]
            if not cells:
                continue
            nats = [c["mean_nats_per_token"] for c in cells]
            lo, hi = bootstrap_ci(nats, n_boot=n_boot, seed=boot_seed)
            entry[arm] = {
                "mean_nats_per_token": statistics.fmean(nats),
                "stdev_nats_per_token": (
                    statistics.stdev(nats) if len(nats) > 1 else 0.0
                ),
                "ci_lo_nats_per_token": lo,
                "ci_hi_nats_per_token": hi,
                "trap_rate": statistics.fmean(c["trap_rate"] for c in cells),
                "mean_log_surviving_mass": statistics.fmean(
                    c["mean_log_surviving_mass"] for c in cells
                ),
                "ess_fraction": statistics.fmean(c["ess_fraction"] for c in cells),
                "tokens_per_s": statistics.fmean(c["tokens_per_s"] for c in cells),
                "n_repeats": len(cells),
                # -- graded dead ends ------------------------------------- #
                "hard_dead_ends": sum(c["hard_dead_ends"] for c in cells),
                "sustained_trap_rate": statistics.fmean(
                    c["sustained_trap_rate"] for c in cells
                ),
                "starved_rate": statistics.fmean(c["starved_rate"] for c in cells),
                "terminal_trap_rate": statistics.fmean(
                    c["terminal_trap_rate"] for c in cells
                ),
                "min_log_surviving_mass": statistics.fmean(
                    c["min_log_surviving_mass"] for c in cells
                ),
                "mean_eff_branching": statistics.fmean(
                    c["mean_eff_branching"] for c in cells
                ),
                "median_legal_tokens": statistics.median(
                    [c["median_legal_tokens"] for c in cells]
                ),
            }

        # -- the paired analysis ------------------------------------------- #
        by_cell: dict[tuple, dict] = {}
        for r in records:
            if r["target_len"] != length or np.isnan(r["mean_nats_per_token"]):
                continue
            key = (r.get("prompt_id"), r.get("seed"), r["target_len"])
            by_cell.setdefault(key, {})[r["arm"]] = r

        pairs = [p for p in by_cell.values() if ARM_SMC in p and ARM_LOCAL in p]
        deltas = [
            pair[ARM_SMC]["mean_nats_per_token"] - pair[ARM_LOCAL]["mean_nats_per_token"]
            for pair in pairs
        ]

        # The dead-end claim gets the same paired treatment as the nats claim.
        # Each of these is tested separately because they turn out to behave very
        # differently: the RATE measures are degenerate under this constraint
        # (it leaves ~45% of the vocabulary legal, so sustained corners never
        # form), while the DEPTH measures discriminate sharply. Reporting all
        # three keeps that visible instead of quietly picking the winner.
        entry["deadend"] = {}
        for metric in ("sustained_trap_rate", "terminal_trap_rate",
                       "min_log_surviving_mass"):
            md = [
                pair[ARM_SMC][metric] - pair[ARM_LOCAL][metric]
                for pair in pairs
                if np.isfinite(pair[ARM_SMC][metric])
                and np.isfinite(pair[ARM_LOCAL][metric])
            ]
            if not md:
                continue
            lo_, hi_ = paired_bootstrap_ci(md, n_boot=n_boot, seed=boot_seed)
            _, p_ = wilcoxon_signed_rank(md)
            nonzero = sum(1 for d in md if d != 0.0)
            entry["deadend"][metric] = {
                "gap": statistics.fmean(md),
                "ci_lo": lo_,
                "ci_hi": hi_,
                "wilcoxon_p": p_,
                "n_pairs": len(md),
                # Wilcoxon drops zero deltas; with none left the test is vacuous
                # rather than non-significant, and must be reported as such.
                "n_nonzero": nonzero,
                "degenerate": nonzero == 0,
                "excludes_zero": bool(
                    np.isfinite(lo_) and np.isfinite(hi_) and (lo_ > 0.0 or hi_ < 0.0)
                ),
            }

        if deltas:
            glo, ghi = paired_bootstrap_ci(deltas, n_boot=n_boot, seed=boot_seed)
            w_stat, p_value = wilcoxon_signed_rank(deltas)
            mean_delta = statistics.fmean(deltas)
            entry["gap_nats_per_token"] = mean_delta
            entry["gap_ci_lo"] = glo
            entry["gap_ci_hi"] = ghi
            entry["gap_total_nats"] = mean_delta * length
            entry["gap_n_pairs"] = len(deltas)
            entry["wilcoxon_W"] = w_stat
            entry["wilcoxon_p"] = p_value
            # "Significant" here means the paired bootstrap CI excludes zero.
            entry["gap_excludes_zero"] = bool(
                np.isfinite(glo) and np.isfinite(ghi) and (glo > 0.0 or ghi < 0.0)
            )
        summary.append(entry)
    return summary


def print_report(summary: list[dict]) -> None:
    print()
    print("=" * 94)
    print("CONSTRAINED DECODING BIAS  --  Arm A (local filter) vs Arm B (SMC)")
    print("=" * 94)
    header = (
        f"{'Len':>4}  {'Arm':<12} {'nats/token':>12} {'95% CI':>20} "
        f"{'trap':>7} {'log Z/step':>11} {'ESS frac':>9} {'tok/s':>7} {'n':>4}"
    )
    print(header)
    print("-" * 94)
    for entry in summary:
        for arm in (ARM_LOCAL, ARM_SMC):
            if arm not in entry:
                continue
            a = entry[arm]
            ci = f"[{a['ci_lo_nats_per_token']:+.3f}, {a['ci_hi_nats_per_token']:+.3f}]"
            print(
                f"{entry['target_len']:>4}  {arm:<12} "
                f"{a['mean_nats_per_token']:>12.4f} "
                f"{ci:>20} "
                f"{a['trap_rate']:>7.3f} "
                f"{a['mean_log_surviving_mass']:>11.4f} "
                f"{a['ess_fraction']:>9.3f} "
                f"{a['tokens_per_s']:>7.1f} "
                f"{a['n_repeats']:>4}"
            )
        if "gap_nats_per_token" in entry:
            gap_ci = f"[{entry['gap_ci_lo']:+.3f}, {entry['gap_ci_hi']:+.3f}]"
            star = "  *" if entry.get("gap_excludes_zero") else "   "
            print(
                f"{'':>4}  {'-> GAP':<12} {entry['gap_nats_per_token']:>12.4f} "
                f"{gap_ci:>20}{star}  paired n={entry['gap_n_pairs']}  "
                f"Wilcoxon W={entry['wilcoxon_W']:.1f} p={entry['wilcoxon_p']:.2e}  "
                f"({entry['gap_total_nats']:+.2f} nats over the sequence)"
            )
        print("-" * 94)
    print()
    print("Positive gap = SMC finds text the base model likes better, at the same")
    print("constraint and the same proposal. That difference is the bias local")
    print("filtering introduces by ignoring log Z.")
    print()
    print("GAP row is the PAIRED statistic: arms differenced within each")
    print("(prompt_id, seed, length) cell, then bootstrapped. Read it in")
    print("preference to the two marginal CIs, which overlap far more readily.")
    print("  *  = paired 95% bootstrap CI excludes zero.")
    print()
    print("Caveat: common-random-number coupling between arms breaks once their")
    print("trajectories diverge, so the pairing unit is the cell, not a coupled")
    print("sample path. Wilcoxon p is a normal approximation -- do not quote it")
    print("below about n=10 pairs.")
    print()

    # -- dead ends, graded --------------------------------------------------- #
    print("=" * 94)
    print("DEAD ENDS  --  graded. 'hard' (log Z = -inf) is the unreachable floor.")
    print("=" * 94)
    print(
        f"{'Len':>4}  {'Arm':<12} {'sustained':>10} {'starved':>8} {'terminal':>9} "
        f"{'min logZ':>9} {'eff branch':>11} {'legal tok':>10} {'hard':>5}"
    )
    print("-" * 94)
    for entry in summary:
        for arm in (ARM_LOCAL, ARM_SMC):
            if arm not in entry:
                continue
            a = entry[arm]
            print(
                f"{entry['target_len']:>4}  {arm:<12} "
                f"{a['sustained_trap_rate']:>10.4f} "
                f"{a['starved_rate']:>8.4f} "
                f"{a['terminal_trap_rate']:>9.4f} "
                f"{a['min_log_surviving_mass']:>9.3f} "
                f"{a['mean_eff_branching']:>11.1f} "
                f"{a['median_legal_tokens']:>10.0f} "
                f"{a['hard_dead_ends']:>5}"
            )
        for metric, d in entry.get("deadend", {}).items():
            label = {"sustained_trap_rate": "sustained",
                     "terminal_trap_rate": "terminal",
                     "min_log_surviving_mass": "min logZ"}[metric]
            if d["degenerate"]:
                print(f"{'':>4}  {'-> GAP ' + label:<20} "
                      f"{d['gap']:>10.4f}   vacuous: all {d['n_pairs']} deltas "
                      f"are exactly 0")
                continue
            ci = f"[{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}]"
            star = " *" if d["excludes_zero"] else "  "
            print(f"{'':>4}  {'-> GAP ' + label:<20} {d['gap']:>10.4f}  {ci}{star}"
                  f"  p={d['wilcoxon_p']:.2e}  ({d['n_nonzero']}/{d['n_pairs']} nonzero)")
        print("-" * 94)
    print()
    print("sustained  = fraction of steps inside a run of >= --dead-end-window")
    print("             consecutive trap steps. Intended as THE dead-end metric;")
    print("             see the caveat below -- it does not fire here.")
    print("starved    = fraction of steps with effective branching exp(H(q)) below")
    print("             --starve-threshold, i.e. fewer than that many real choices.")
    print("terminal   = fraction of particles that ENDED in a trap state.")
    print("min logZ   = deepest corner reached over the sequence.")
    print("eff branch = mean exp(H(q)); 'legal tok' = median |legal vocabulary|.")
    print("hard       = log Z = -inf. Structurally unreachable under a")
    print("             word-length constraint; reported as an honest floor only.")
    print()
    print("READ THIS BEFORE QUOTING THE DEAD-END NUMBERS:")
    print("  The word-length constraint leaves ~14.5k of 32k tokens legal at the")
    print("  median, so it is too weak to corner the model. Both RATE-based")
    print("  notions (hard, sustained) are therefore ~0 in both arms -- that is a")
    print("  property of the TASK, not evidence that local filtering avoids dead")
    print("  ends. The DEPTH measures (min logZ, terminal) do discriminate, and")
    print("  they are the defensible claim until a genuinely cornering constraint")
    print("  is added.")
    print()
    print("  Note 'starved' does NOT favour SMC. Resampling concentrates particles")
    print("  in low-entropy, high-confidence states, so SMC shows FEWER effective")
    print("  choices. That measures decisiveness, not cornering; it is reported")
    print("  because it is informative, not because it supports the hypothesis.")
    print()


def build_chart(summary: list[dict], path: Path) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except Exception as exc:
        return f"matplotlib not installed in this venv ({exc})"

    lengths = [e["target_len"] for e in summary]
    surface, page = "#fcfcfb", "#f9f9f7"
    ink, ink2, muted, grid, base = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), dpi=200)
    fig.patch.set_facecolor(page)

    def style(ax, title, ylabel):
        ax.set_facecolor(surface)
        ax.set_title(title, fontsize=12, color=ink, pad=12, loc="left", fontweight="bold")
        ax.set_xlabel("sequence length (tokens)", fontsize=9, color=muted)
        ax.set_ylabel(ylabel, fontsize=9, color=muted)
        ax.tick_params(labelsize=9, colors=muted, length=0)
        ax.yaxis.grid(True, color=grid, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(base)
        ax.set_xticks(lengths)

    # Panel 1 -- naturalness, with 95% bootstrap CIs (not stdev)
    ax = axes[0]
    for arm in (ARM_SMC, ARM_LOCAL):
        rows = [e for e in summary if arm in e]
        xs = [e["target_len"] for e in rows]
        ys = [e[arm]["mean_nats_per_token"] for e in rows]
        lo = [y - e[arm]["ci_lo_nats_per_token"] for y, e in zip(ys, rows)]
        hi = [e[arm]["ci_hi_nats_per_token"] - y for y, e in zip(ys, rows)]
        ax.errorbar(xs, ys, yerr=[lo, hi], color=ARM_COLOR[arm], linewidth=2.0,
                    marker="o", markersize=8, capsize=4, zorder=3)
    style(ax, "Naturalness under base model", "mean nats / token  (higher is better)")

    # Panel 2 -- the paired gap, with its paired bootstrap CI
    ax = axes[1]
    rows = [e for e in summary if "gap_nats_per_token" in e]
    xs = [e["target_len"] for e in rows]
    ys = [e["gap_nats_per_token"] for e in rows]
    lo = [y - e["gap_ci_lo"] for y, e in zip(ys, rows)]
    hi = [e["gap_ci_hi"] - y for y, e in zip(ys, rows)]
    ax.bar(xs, ys, width=max(2.0, min(lengths) * 0.35), color=ARM_COLOR[ARM_SMC],
           edgecolor=surface, linewidth=2.0, zorder=3)
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=ink2, capsize=4,
                linewidth=1.4, zorder=4)
    ax.axhline(0, color=base, linewidth=0.8, zorder=2)
    for x, y, e in zip(xs, ys, rows):
        star = "*" if e.get("gap_excludes_zero") else ""
        ax.annotate(f"{y:+.3f}{star}", xy=(x, e["gap_ci_hi"] if y >= 0 else e["gap_ci_lo"]),
                    xytext=(0, 5 if y >= 0 else -14),
                    textcoords="offset points", ha="center", fontsize=9, color=ink2)
    style(ax, "Bias of local filtering  (paired, 95% CI)",
          "SMC - LocalFilter  (nats / token)")

    # Panel 3 -- trap states
    ax = axes[2]
    for arm in (ARM_SMC, ARM_LOCAL):
        xs = [e["target_len"] for e in summary if arm in e]
        ys = [e[arm]["trap_rate"] for e in summary if arm in e]
        ax.plot(xs, ys, color=ARM_COLOR[arm], linewidth=2.0, marker="o",
                markersize=8, zorder=3)
    style(ax, "Trap-state rate", "fraction of steps  (lower is better)")

    fig.legend(
        handles=[Patch(facecolor=ARM_COLOR[a], label=a) for a in (ARM_SMC, ARM_LOCAL)],
        loc="lower center", ncol=2, frameon=False, fontsize=10,
        bbox_to_anchor=(0.5, 0.0), labelcolor=ink2,
    )
    fig.tight_layout(rect=(0.01, 0.07, 0.99, 0.99))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def emit(payload: dict) -> None:
    sys.stdout.write("\n" + MARKER + json.dumps(payload) + "\n")
    sys.stdout.flush()


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        sha = out.stdout.strip()
        if not sha:
            return "unknown"
        dirty = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        )
        return sha + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def file_sha256(path: str) -> str:
    """SHA-256 of the weights, so a result set names the exact model it used."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 22), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return "unknown"


def prompt_hash(prompt: str) -> str:
    """Stable short id for a prompt -- the first component of the pairing key.

    Only one prompt is swept today, but keying on it now means the multi-prompt
    set can be added later without invalidating existing CSVs.
    """
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:10]


def provenance(args: argparse.Namespace, model_sha: str) -> dict:
    return {
        "git_sha": git_sha(),
        "model_file": Path(args.model_path).name,
        "model_sha256": model_sha,
        "prompt_id": prompt_hash(args.prompt),
        "n_ctx": args.n_ctx,
        "f16_kv": bool(llp.LLaMAConfig.f16_kv),
        "kv_bytes_per_token": llp.LLaMAConfig.kv_bytes_per_token(),
        "particles": args.particles,
        "ess_threshold": args.ess_threshold,
        "trap_threshold": args.trap_threshold,
        "repeats": args.repeats,
        "base_seed": args.seed,
        "n_boot": args.n_boot,
        "boot_seed": args.boot_seed,
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Measure the bias of local constrained decoding vs SMC.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model-path", default=DEFAULT_MODEL)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--lengths", type=int, nargs="+", default=[10, 20, 30],
                   help="Sequence lengths to sweep.")
    p.add_argument("--particles", type=int, default=8)
    p.add_argument("--repeats", type=int, default=30,
                   help="Seeds per cell. Each seed runs both arms, and the two "
                        "are differenced for the paired test, so this is the n "
                        "of the inferential claim. Was 3; 30 is the floor for "
                        "the normal-approximation Wilcoxon.")
    p.add_argument("--ess-threshold", type=float, default=0.5,
                   help="smc_standard resamples when ESS drops below this fraction.")
    p.add_argument("--trap-threshold", type=float, default=-5.0,
                   help="A step counts as a trap when log Z_t falls below this "
                        "(-5 nats leaves ~0.7%% of the mass).")
    p.add_argument("--dead-end-window", type=int, default=3,
                   help="A dead end is >= this many CONSECUTIVE trap steps. One "
                        "low-mass step is recoverable; a run of them is a corner "
                        "the particle cannot leave.")
    p.add_argument("--starve-threshold", type=float, default=2.0,
                   help="A step is 'starved' when its effective branching factor "
                        "exp(H(q_t)) falls below this -- fewer than this many "
                        "real choices.")
    p.add_argument("--n-ctx", type=int, default=4096,
                   help="KV cache. Shared across particles, so it fills fast.")
    p.add_argument("--f16-kv", dest="f16_kv", action="store_true", default=True,
                   help="FP16 KV cache. On by default: llama.cpp's own default "
                        "is FP32, which doubles the per-context allocation for "
                        "no measurable gain at these horizons.")
    p.add_argument("--no-f16-kv", dest="f16_kv", action="store_false",
                   help="Revert to llama.cpp's FP32 KV cache (a control).")
    p.add_argument("--seed", type=int, default=0,
                   help="Base seed. Replicate i uses seed base+i, logged per row "
                        "as `seed`; the actual RNG seed also mixes in the "
                        "sequence length and is logged as `rng_seed`.")
    p.add_argument("--n-boot", type=int, default=10000,
                   help="Bootstrap resamples for every CI.")
    p.add_argument("--boot-seed", type=int, default=12345,
                   help="Seed for the bootstrap itself, so CIs are reproducible.")
    p.add_argument("--allow-eos", action="store_true",
                   help="Let sequences stop early at EOS. Off by default so both "
                        "arms are compared over equal-length sequences.")
    p.add_argument("--text-chars", type=int, default=160)
    p.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    p.add_argument("--csv-name", default="results_csv/constrained_decoding_results.csv")
    p.add_argument("--chart", action="store_true",
                   help="Render a PNG (needs matplotlib in this venv).")
    p.add_argument("--chart-name", default="figures/archive/constrained_decoding_bias.png")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if not os.path.isfile(args.model_path):
        print(f"GGML weights not found: {args.model_path}", file=sys.stderr)
        return 2

    llp.LLaMAConfig.set_model_path(args.model_path)
    llp.LLaMAConfig.set_n_ctx(args.n_ctx)
    llp.LLaMAConfig.set_f16_kv(args.f16_kv)

    prompt_id = prompt_hash(args.prompt)
    seeds = [args.seed + i for i in range(args.repeats)]
    n_runs = len(args.lengths) * len(seeds) * 2
    kv_per_ctx = args.n_ctx * llp.LLaMAConfig.kv_bytes_per_token()

    print("=" * 94)
    print("Constrained decoding: local filtering vs SMC")
    print("=" * 94)
    print(f"  model      : {Path(args.model_path).name}")
    print(f"  prompt     : {args.prompt!r}   (prompt_id {prompt_id})")
    print(f"  constraint : every word <= 5 characters (examples/constraints.py)")
    print(f"  lengths    : {args.lengths}")
    print(f"  particles  : {args.particles}   seeds/cell: {len(seeds)}   "
          f"n_ctx: {args.n_ctx}   f16_kv: {args.f16_kv}")
    print(f"  seeds      : {seeds[0]}..{seeds[-1]}   runs: {n_runs}")
    print(f"  trap       : log Z < {args.trap_threshold}")
    # Each run allocates one llama context and frees it in run_condition's
    # finally. Without that free this sweep would retain n_runs * kv_per_ctx.
    print(f"  KV/context : {kv_per_ctx / 1e9:.3f} GB "
          f"({llp.LLaMAConfig.kv_bytes_per_token() / 1024:.0f} KiB/token)   "
          f"peak held: 1 context   (unfreed would be "
          f"{n_runs * kv_per_ctx / 1e9:.0f} GB)")
    print("=" * 94)

    init_start = time.perf_counter()
    # Build the vocabulary once. Constructing a throwaway model forces the
    # weights to load, which is also where TokenCategorical.vocab gets set.
    warm = ConstraintModel(args.prompt, 1, MaskCache([], args.allow_eos))
    vocab_strs = [str(t) for t in warm.vocab()]
    # `del warm` drops the Python reference but not the C context behind it.
    try:
        llama_cpp.llama_free(warm.llama.ctx)
    except Exception:
        pass
    del warm
    masks = MaskCache(vocab_strs, args.allow_eos)
    init_time = time.perf_counter() - init_start

    model_sha = file_sha256(args.model_path)
    prov = provenance(args, model_sha)
    print(f"\nvocab: {len(vocab_strs)} tokens   model load: {init_time:.2f}s")
    print(f"git: {prov['git_sha']}   model sha256: {model_sha[:16]}...\n")

    records: list[dict] = []
    total_start = time.perf_counter()

    run_i = 0
    for length in args.lengths:
        for repeat, seed in enumerate(seeds):
            for arm in (ARM_LOCAL, ARM_SMC):
                run_i += 1
                print(f"  [{run_i:>4}/{n_runs}] len={length:<3} seed={seed:<5} "
                      f"arm={arm:<12} ...", end="", flush=True)
                record = run_condition(
                    arm, length, repeat, seed, prompt_id, args, masks
                )
                record.update(prov)
                records.append(record)
                print(
                    f" nats/token={record['mean_nats_per_token']:+.4f}"
                    f"  trap={record['trap_rate']:.3f}"
                    f"  ESS={record['ess']:.1f}"
                    f"  {record['wall_time_s']:.1f}s"
                )
                # Stream one marker per cell for live consumption.
                emit({"ok": True, "engine": "llamppl-constrained",
                      "record": record, "partial": True})

    total_wall = time.perf_counter() - total_start

    summary = summarize(records, args.lengths,
                        n_boot=args.n_boot, boot_seed=args.boot_seed)
    print_report(summary)

    out_dir = Path(args.output_dir)
    csv_path = out_dir / args.csv_name
    write_csv(records, csv_path)
    print(f"CSV   -> {csv_path}")

    if args.chart:
        err = build_chart(summary, out_dir / args.chart_name)
        print(f"CHART -> {'skipped: ' + err if err else out_dir / args.chart_name}")

    # Final payload. Carries the standard harness fields so
    # benchmark_llm_engines.py can ingest this as an engine run unchanged.
    total_tokens = sum(r["mean_tokens"] * r["particles"] for r in records)
    emit({
        "ok": True,
        "engine": "llamppl-constrained",
        "model": Path(args.model_path).name,
        "init_time_s": init_time,
        "generation_time_s": total_wall,
        "output_tokens": int(total_tokens),
        "token_source": "llamppl.step_count",
        "output_text": records[-1]["sample_text"] if records else "",
        "experiment": "constrained_decoding_bias",
        "constraint": "word_length<=5",
        "particles": args.particles,
        "repeats": args.repeats,
        "trap_threshold": args.trap_threshold,
        "provenance": prov,
        "summary": summary,
        "records": records,
    })
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
