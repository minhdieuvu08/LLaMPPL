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
  constrained_decoding_results.csv          one row per (arm, length, repeat)
  @@BENCHMARK_JSON@@ marker lines           for benchmark_llm_engines.py
  constrained_decoding_bias.png             optional (--chart)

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
import io
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import llamppl as llp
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
# --------------------------------------------------------------------------- #


def can_follow(str_so_far, s):
    """Every word must be at most 5 characters long. (examples/constraints.py)"""
    if isinstance(s, llp.Token):
        s = str(s)
    if len(s.strip()) > 5:
        return False
    if len(s.strip()) == 0:
        return True
    if not s[0].isalpha():
        return True
    if len(str_so_far) == 0:
        return True  # First token, can be alphanumeric
    words = str_so_far.split()
    if len(words) >= 1 and len(words[-1]) + len(s) <= 5:
        return True
    else:
        return False


def state_key(s: str) -> int:
    """Everything can_follow reads about the prefix, collapsed to one integer.

    can_follow only inspects `len(str_so_far) == 0` and `len(words[-1])`, so the
    legality mask over the whole vocabulary is a function of this key alone.
    That turns a 32k-token scan per step into a handful of cached arrays --
    without it this experiment is ~40M Python calls and takes hours.
    """
    if len(s) == 0:
        return -1
    words = s.split()
    return len(words[-1]) if words else 0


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
        self.n = 0
        self.dead_end = False

    # -- the step ----------------------------------------------------------- #

    def step(self):
        logits = self.context.logits()  # raw logits, does not advance the context
        base_lp = lognormalize(logits)  # log p(. | prefix), unconstrained

        mask = self.masks.get(self.s)
        legal_lp = base_lp + mask
        log_Z = logsumexp(legal_lp)  # == the importance weight increment

        if not np.isfinite(log_Z):
            # No legal continuation at all -- a true dead end.
            self.dead_end = True
            self.condition(False)
            return

        q_logprobs = legal_lp - log_Z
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
        if not self.dead_end and not np.isinf(self.weight):
            self.weight = 0.0


# --------------------------------------------------------------------------- #
# Running one condition
# --------------------------------------------------------------------------- #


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


def run_condition(
    arm: str,
    target_len: int,
    repeat: int,
    args: argparse.Namespace,
    masks: MaskCache,
) -> dict:
    """One (arm, length, repeat) cell. Returns a record dict."""
    # Same seed for both arms at a given (length, repeat) so the comparison is
    # reproducible; the arms consume randomness differently so this is not a
    # paired design, which is why we average over --repeats.
    np.random.seed(args.seed + 1000 * repeat + target_len)

    cls = LocalFilter if arm == ARM_LOCAL else ConstraintModel
    model = cls(args.prompt, target_len, masks)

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
            sum(1 for z in p.log_masses if z < args.trap_threshold) / len(p.log_masses)
            if p.log_masses
            else float("nan")
        )
        for p in particles
    ]

    lengths = [p.n for p in particles]
    best = int(np.argmax(w))

    return {
        "arm": arm,
        "target_len": target_len,
        "repeat": repeat,
        "particles": args.particles,
        "mean_nats_per_token": wmean(per_particle_nats),
        "mean_log_surviving_mass": wmean(per_particle_mass),
        "trap_rate": wmean(per_particle_trap),
        "ess": ess,
        "ess_fraction": ess / args.particles if args.particles else float("nan"),
        "dead_ends": sum(1 for p in particles if p.dead_end),
        "mean_tokens": float(np.mean(lengths)) if lengths else 0.0,
        "mask_builds": masks.builds,
        "wall_time_s": wall,
        "tokens_per_s": (sum(lengths) / wall) if wall > 0 else float("nan"),
        "sample_text": str(particles[best])[: args.text_chars],
    }


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

CSV_FIELDS = [
    "arm",
    "target_len",
    "repeat",
    "particles",
    "mean_nats_per_token",
    "mean_log_surviving_mass",
    "trap_rate",
    "ess",
    "ess_fraction",
    "dead_ends",
    "mean_tokens",
    "wall_time_s",
    "tokens_per_s",
    "sample_text",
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


def summarize(records: list[dict], lengths: list[int]) -> list[dict]:
    """Collapse repeats -> one row per (arm, length), plus the Arm B - Arm A gap."""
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
            entry[arm] = {
                "mean_nats_per_token": statistics.fmean(
                    c["mean_nats_per_token"] for c in cells
                ),
                "stdev_nats_per_token": (
                    statistics.stdev([c["mean_nats_per_token"] for c in cells])
                    if len(cells) > 1
                    else 0.0
                ),
                "trap_rate": statistics.fmean(c["trap_rate"] for c in cells),
                "mean_log_surviving_mass": statistics.fmean(
                    c["mean_log_surviving_mass"] for c in cells
                ),
                "ess_fraction": statistics.fmean(c["ess_fraction"] for c in cells),
                "tokens_per_s": statistics.fmean(c["tokens_per_s"] for c in cells),
                "n_repeats": len(cells),
            }
        if ARM_SMC in entry and ARM_LOCAL in entry:
            entry["gap_nats_per_token"] = (
                entry[ARM_SMC]["mean_nats_per_token"]
                - entry[ARM_LOCAL]["mean_nats_per_token"]
            )
            entry["gap_total_nats"] = entry["gap_nats_per_token"] * length
        summary.append(entry)
    return summary


def print_report(summary: list[dict]) -> None:
    print()
    print("=" * 94)
    print("CONSTRAINED DECODING BIAS  --  Arm A (local filter) vs Arm B (SMC)")
    print("=" * 94)
    header = (
        f"{'Len':>4}  {'Arm':<12} {'nats/token':>12} {'trap rate':>10} "
        f"{'log Z/step':>11} {'ESS frac':>9} {'tok/s':>8}"
    )
    print(header)
    print("-" * 94)
    for entry in summary:
        for arm in (ARM_LOCAL, ARM_SMC):
            if arm not in entry:
                continue
            a = entry[arm]
            print(
                f"{entry['target_len']:>4}  {arm:<12} "
                f"{a['mean_nats_per_token']:>12.4f} "
                f"{a['trap_rate']:>10.3f} "
                f"{a['mean_log_surviving_mass']:>11.4f} "
                f"{a['ess_fraction']:>9.3f} "
                f"{a['tokens_per_s']:>8.1f}"
            )
        if "gap_nats_per_token" in entry:
            print(
                f"{'':>4}  {'-> GAP':<12} {entry['gap_nats_per_token']:>12.4f}"
                f"   nats/token  ({entry['gap_total_nats']:+.2f} nats over the sequence)"
            )
        print("-" * 94)
    print()
    print("Positive gap = SMC finds text the base model likes better, at the same")
    print("constraint and the same proposal. That difference is the bias local")
    print("filtering introduces by ignoring log Z.")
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

    # Panel 1 -- naturalness
    ax = axes[0]
    for arm in (ARM_SMC, ARM_LOCAL):
        xs = [e["target_len"] for e in summary if arm in e]
        ys = [e[arm]["mean_nats_per_token"] for e in summary if arm in e]
        es = [e[arm]["stdev_nats_per_token"] for e in summary if arm in e]
        ax.errorbar(xs, ys, yerr=es, color=ARM_COLOR[arm], linewidth=2.0,
                    marker="o", markersize=8, capsize=4, zorder=3)
    style(ax, "Naturalness under base model", "mean nats / token  (higher is better)")

    # Panel 2 -- the gap
    ax = axes[1]
    xs = [e["target_len"] for e in summary if "gap_nats_per_token" in e]
    ys = [e["gap_nats_per_token"] for e in summary if "gap_nats_per_token" in e]
    ax.bar(xs, ys, width=max(2.0, min(lengths) * 0.35), color=ARM_COLOR[ARM_SMC],
           edgecolor=surface, linewidth=2.0, zorder=3)
    ax.axhline(0, color=base, linewidth=0.8, zorder=2)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:+.3f}", xy=(x, y), xytext=(0, 5 if y >= 0 else -14),
                    textcoords="offset points", ha="center", fontsize=9, color=ink2)
    style(ax, "Bias of local filtering", "SMC - LocalFilter  (nats / token)")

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
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def emit(payload: dict) -> None:
    sys.stdout.write("\n" + MARKER + json.dumps(payload) + "\n")
    sys.stdout.flush()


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
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--ess-threshold", type=float, default=0.5,
                   help="smc_standard resamples when ESS drops below this fraction.")
    p.add_argument("--trap-threshold", type=float, default=-5.0,
                   help="A step counts as a trap when log Z_t falls below this "
                        "(-5 nats leaves ~0.7%% of the mass).")
    p.add_argument("--n-ctx", type=int, default=4096,
                   help="KV cache. Shared across particles, so it fills fast.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-eos", action="store_true",
                   help="Let sequences stop early at EOS. Off by default so both "
                        "arms are compared over equal-length sequences.")
    p.add_argument("--text-chars", type=int, default=160)
    p.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    p.add_argument("--csv-name", default="constrained_decoding_results.csv")
    p.add_argument("--chart", action="store_true",
                   help="Render a PNG (needs matplotlib in this venv).")
    p.add_argument("--chart-name", default="constrained_decoding_bias.png")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if not os.path.isfile(args.model_path):
        print(f"GGML weights not found: {args.model_path}", file=sys.stderr)
        return 2

    llp.LLaMAConfig.set_model_path(args.model_path)
    llp.LLaMAConfig.set_n_ctx(args.n_ctx)

    print("=" * 94)
    print("Constrained decoding: local filtering vs SMC")
    print("=" * 94)
    print(f"  model      : {Path(args.model_path).name}")
    print(f"  prompt     : {args.prompt!r}")
    print(f"  constraint : every word <= 5 characters (examples/constraints.py)")
    print(f"  lengths    : {args.lengths}")
    print(f"  particles  : {args.particles}   repeats: {args.repeats}   "
          f"n_ctx: {args.n_ctx}")
    print(f"  trap       : log Z < {args.trap_threshold}")
    print("=" * 94)

    init_start = time.perf_counter()
    # Build the vocabulary once. Constructing a throwaway model forces the
    # weights to load, which is also where TokenCategorical.vocab gets set.
    warm = ConstraintModel(args.prompt, 1, MaskCache([], args.allow_eos))
    vocab_strs = [str(t) for t in warm.vocab()]
    del warm
    masks = MaskCache(vocab_strs, args.allow_eos)
    init_time = time.perf_counter() - init_start
    print(f"\nvocab: {len(vocab_strs)} tokens   model load: {init_time:.2f}s\n")

    records: list[dict] = []
    total_start = time.perf_counter()

    for length in args.lengths:
        for repeat in range(args.repeats):
            for arm in (ARM_LOCAL, ARM_SMC):
                print(f"  len={length:<3} repeat={repeat} arm={arm:<12} ...",
                      end="", flush=True)
                record = run_condition(arm, length, repeat, args, masks)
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

    summary = summarize(records, args.lengths)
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
        "summary": summary,
        "records": records,
    })
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
