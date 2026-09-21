#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bridge_generation.py
====================

Experiment #3: conditioning on the FUTURE.

Fix a prefix and an exact required suffix. Generate the bridge in between.

    Arm A  "LocalFilter"  -- the Ollama baseline. Tell the model in the prompt
                             which ending it should aim for, generate the bridge
                             left-to-right, and hope. The suffix is never
                             observed, and the weight is discarded
                             (`self.weight = 0.0`), so nothing steers.

    Arm B  "Bridge"       -- observe the suffix. The particle weight literally
                             becomes log P(suffix | prefix + bridge), so bridges
                             that write themselves into a corner die at the next
                             resample.

Both arms see the IDENTICAL prompt (including the instruction naming the target
ending, when --instruct is on), so the only difference is whether the future is
conditioned on. That makes log P(suffix) directly comparable between arms and
keeps the baseline as strong as it can honestly be.

The twist (why this works at all)
---------------------------------
Observing the suffix only at the final step delivers all the evidence after
every resampling opportunity has passed -- that is importance sampling, not
sequential steering. So at each bridge step we score the *increment*

    log P(suffix | prefix + bridge_1..t)  -  log P(suffix | prefix + bridge_1..t-1)

which telescopes to exactly log P(suffix | full bridge) but spreads the evidence
across the run, where resampling can act on it. `--twist none` reverts to the
lump-sum version; comparing the two shows that *when* evidence arrives matters
as much as its total.

Metrics
-------
  exact-match rate    fraction of particles whose greedy continuation after the
                      bridge reproduces the suffix token-for-token. Measured
                      identically for both arms and never fed back into the run.
  mean log P(suffix)  posterior-weighted log P(suffix | prefix + bridge).
                      Higher (less negative) = the ending actually fits.

Outputs
-------
  results_csv/bridge_generation_results.csv  one row per (arm, sweep, length/particles, repeat)
  @@BENCHMARK_JSON@@ marker lines     for benchmark_llm_engines.py
  figures/archive/bridge_generation.png      with --chart

Run
---
  ~/Projects/llamppl/llamppl_env/bin/python \
      ~/Projects/llamppl/experiments/bridge_generation.py --chart

  # quick sanity pass first (~1 min):
  ... bridge_generation.py --smoke
"""

from __future__ import annotations

import argparse
import contextlib
import copy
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
from llamppl import llama_cpp
from llamppl.util import lognormalize, logsumexp

MARKER = "@@BENCHMARK_JSON@@"

DEFAULT_MODEL = str(Path.home() / "Projects/llamppl/models/tinyllama-1.1b-chat-q4_0.bin")
DEFAULT_PREFIX = " The old lighthouse had stood for a hundred years, but"
DEFAULT_SUFFIX = " the storm finally took it."

ARM_LOCAL = "LocalFilter"
ARM_BRIDGE = "Bridge"

# Categorical slots 1 and 2 of the CVD-validated palette.
ARM_COLOR = {ARM_BRIDGE: "#2a78d6", ARM_LOCAL: "#eb6834"}


# --------------------------------------------------------------------------- #
# Constraint + shared state (mask caching carried over from experiment #1)
# --------------------------------------------------------------------------- #


def can_follow(str_so_far, s):
    """Every word at most 5 characters. (examples/constraints.py)"""
    if isinstance(s, llp.Token):
        s = str(s)
    if len(s.strip()) > 5:
        return False
    if len(s.strip()) == 0:
        return True
    if not s[0].isalpha():
        return True
    if len(str_so_far) == 0:
        return True
    words = str_so_far.split()
    if len(words) >= 1 and len(words[-1]) + len(s) <= 5:
        return True
    else:
        return False


def state_key(s: str) -> int:
    if len(s) == 0:
        return -1
    words = s.split()
    return len(words[-1]) if words else 0


class SharedState:
    """Immutable-ish data every particle reads: vocab, suffix, legality masks.

    __deepcopy__ returns self. This is the optimization from experiment #1 and it
    is load-bearing here too: smc_standard deep-copies the model per particle AND
    again on every resample, so without it each particle carries a private copy of
    the 32k vocabulary and every cached mask array, the cache never hits, and the
    copying dominates the runtime.
    """

    def __init__(self, vocab_strs, suffix_ids, suffix_text, constraint: str):
        self.vocab_strs = vocab_strs
        self.suffix_ids = suffix_ids
        self.suffix_text = suffix_text
        self.constraint = constraint
        self._cache: dict[int, np.ndarray] = {}
        self.mask_builds = 0

    def __deepcopy__(self, memo):
        return self

    def mask(self, s: str):
        """Legality mask, or None when running unconstrained."""
        if self.constraint == "none":
            return None
        key = state_key(s)
        mask = self._cache.get(key)
        if mask is None:
            self.mask_builds += 1
            mask = np.array(
                [0.0 if can_follow(s, v) else -np.inf for v in self.vocab_strs],
                dtype=np.float64,
            )
            mask[llp.EOS] = -np.inf
            self._cache[key] = mask
        return mask


# --------------------------------------------------------------------------- #
# Arm B -- the bridge model
# --------------------------------------------------------------------------- #


class BridgeModel(llp.Model):
    def __init__(self, shared: SharedState, prompt: str, bridge_len: int,
                 twist: str = "full", twist_every: int = 1):
        super().__init__()
        self.shared = shared
        self.context = self.new_context(prompt)
        self.bridge_len = bridge_len
        self.twist = twist
        self.twist_every = max(1, twist_every)

        self.n = 0
        self.twist_prev = 0.0
        self.log_p_suffix = float("nan")
        self.exact_match = False
        self.token_agreement = 0.0
        self.dead_end = False

    # -- lookahead ---------------------------------------------------------- #

    def _lookahead(self) -> float:
        """log P(suffix | prefix + bridge so far), without advancing self.context.

        LLaMAContext.__deepcopy__ forks cheaply (llama handle and trie are
        shared), but every genuinely new token path still consumes a KV slot --
        which is why the KV budget below counts these.
        """
        forked = copy.deepcopy(self.context)
        return float(forked.observe_tokens(self.shared.suffix_ids))

    def _greedy_stats(self) -> tuple[bool, float]:
        """Would the model's own greedy continuation reproduce the suffix?

        Returns (exact match of the whole suffix, per-position agreement).

        Teacher-forced: we always advance with the true suffix token, so
        agreement is "at position i, given the correct prefix, is the required
        token the argmax?". That graded version stays informative when the exact
        match is ~0, which it is for any suffix more than a few tokens long.
        Cheap, because _lookahead already walked this exact path into the trie.

        Pure measurement -- forked context, never scored, so it cannot influence
        either arm.
        """
        forked = copy.deepcopy(self.context)
        agree = 0
        full = True
        for token_id in self.shared.suffix_ids:
            if int(np.argmax(forked.logits())) == token_id:
                agree += 1
            else:
                full = False
            forked.observe_token(token_id)
        n = len(self.shared.suffix_ids)
        return full, (agree / n if n else 0.0)

    # -- the step ----------------------------------------------------------- #

    def step(self):
        mask = self.shared.mask(self.s)

        if mask is None:
            # Unconstrained bridge: plain ancestral sampling, weight untouched.
            token = self.sample(llp.Transformer(self.context))
        else:
            base_lp = lognormalize(self.context.logits())
            legal_lp = base_lp + mask
            log_Z = logsumexp(legal_lp)
            if not np.isfinite(log_Z):
                self.dead_end = True
                self.condition(False)
                return
            token = self.sample(
                llp.Transformer(self.context),
                proposal=llp.TokenCategorical(legal_lp - log_Z),
            )

        self.s += token
        self.n += 1

        last = self.n >= self.bridge_len
        if self.twist == "full" and (last or self.n % self.twist_every == 0):
            estimate = self._lookahead()
            self.score(estimate - self.twist_prev)  # telescopes to the total
            self.twist_prev = estimate

        if last:
            self.finalize()

    def finalize(self):
        if self.twist == "full":
            # The last step already computed and scored it.
            self.log_p_suffix = self.twist_prev
        else:
            # Lump sum: all the evidence arrives now, after the last resample.
            self.log_p_suffix = self._lookahead()
            self.score(self.log_p_suffix)
        self.exact_match, self.token_agreement = self._greedy_stats()
        self.finish()


# --------------------------------------------------------------------------- #
# Arm A -- the Ollama baseline
# --------------------------------------------------------------------------- #


class LocalFilter(BridgeModel):
    """Generate left-to-right, never observe the suffix, discard the weight.

    Metrics are still measured (on forked contexts) so the two arms are scored by
    exactly the same code -- they just never feed back into generation. All
    particles keep identical weight, so smc_standard's ESS never drops, resampling
    never fires, and the run is K independent draws: precisely what an engine that
    can only push tokens forward is able to do.
    """

    def __init__(self, shared, prompt, bridge_len, **kwargs):
        kwargs["twist"] = "none"
        super().__init__(shared, prompt, bridge_len, **kwargs)

    def step(self):
        super().step()
        if not self.dead_end and not np.isinf(self.weight):
            self.weight = 0.0

    def finalize(self):
        self.log_p_suffix = self._lookahead()  # measured, deliberately NOT scored
        self.exact_match, self.token_agreement = self._greedy_stats()
        self.finish()


# --------------------------------------------------------------------------- #
# Running one condition
# --------------------------------------------------------------------------- #


def effective_sample_size(weights: np.ndarray) -> float:
    if not np.any(np.isfinite(weights)):
        return 0.0
    logw = lognormalize(weights)
    with np.errstate(over="ignore"):
        return float(np.exp(-logsumexp(2.0 * logw)))


def normalized_weights(weights: np.ndarray) -> np.ndarray:
    if not np.any(np.isfinite(weights)):
        return np.full(len(weights), 1.0 / len(weights))
    w = np.exp(lognormalize(weights))
    total = w.sum()
    return w / total if total > 0 else np.full(len(weights), 1.0 / len(weights))


def kv_budget(bridge_len: int, particles: int, suffix_len: int,
              prompt_len: int, twist: str, twist_every: int) -> int:
    """Upper bound on KV slots one condition consumes.

    ActiveLLaMA.eval raises once kv_index + n >= n_ctx, and kv_index only ever
    grows, so this must cover the ENTIRE run of a condition -- lookaheads
    included -- not just the sequence length.
    """
    lookaheads = (bridge_len // max(1, twist_every) + 1) if twist == "full" else 1
    per_particle = bridge_len + suffix_len * (lookaheads + 1)  # +1 for greedy check
    return prompt_len + particles * per_particle + 16


def run_condition(arm: str, bridge_len: int, particles: int, repeat: int,
                  args, shared: SharedState, prompt: str) -> dict:
    np.random.seed(args.seed + 1000 * repeat + 13 * bridge_len + particles)

    cls = LocalFilter if arm == ARM_LOCAL else BridgeModel
    kwargs = {"twist_every": args.twist_every}
    if cls is BridgeModel:
        kwargs["twist"] = args.twist
    model = cls(shared, prompt, bridge_len, **kwargs)

    try:
        start = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            result = llp.smc_standard(model, particles, args.ess_threshold)
        wall = time.perf_counter() - start

        weights = np.array([p.weight for p in result], dtype=np.float64)
        w = normalized_weights(weights)
        ess = effective_sample_size(weights)

        logps = np.array([p.log_p_suffix for p in result], dtype=np.float64)
        matches = np.array([1.0 if p.exact_match else 0.0 for p in result])
        agrees = np.array([p.token_agreement for p in result])
        ok = np.isfinite(logps)

        weighted_logp = (
            float(np.sum(logps[ok] * w[ok]) / np.sum(w[ok])) if np.any(ok) else float("nan")
        )
        weighted_match = float(np.sum(matches * w))
        best = int(np.argmax(w))
        # Model.s holds ONLY the generated bridge -- the prompt lives in the
        # context, not in s. Do not try to strip the prompt off the front.
        bridge_text = str(result[best])

        return {
            "arm": arm,
            "bridge_len": bridge_len,
            "particles": particles,
            "repeat": repeat,
            "twist": args.twist if cls is BridgeModel else "none",
            "exact_match_rate": weighted_match,
            "suffix_token_agreement": float(np.sum(agrees * w)),
            "log10_rejection_attempts": (
                float(-weighted_logp / np.log(10)) if np.isfinite(weighted_logp) else float("nan")
            ),
            "exact_match_any": float(matches.max()) if matches.size else 0.0,
            "mean_log_p_suffix": weighted_logp,
            "best_log_p_suffix": float(np.max(logps[ok])) if np.any(ok) else float("nan"),
            "ess": ess,
            "ess_fraction": ess / particles if particles else float("nan"),
            "dead_ends": sum(1 for p in result if p.dead_end),
            "wall_time_s": wall,
            "bridge_text": bridge_text[: args.text_chars],
        }
    finally:
        # Every particle shares one llama context (ActiveLLaMA.__deepcopy__
        # returns self), and llama_free is otherwise only reachable via reset().
        # Without this a long sweep leaks one full KV allocation per condition.
        try:
            llama_cpp.llama_free(model.llama.ctx)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #

CSV_FIELDS = [
    "sweep", "arm", "bridge_len", "particles", "repeat", "twist",
    "exact_match_rate", "exact_match_any", "suffix_token_agreement",
    "log10_rejection_attempts", "mean_log_p_suffix",
    "best_log_p_suffix", "ess", "ess_fraction", "dead_ends", "wall_time_s",
    "bridge_text",
]


def write_csv(records, path: Path) -> None:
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


def _stats(cells, key):
    vals = [c[key] for c in cells if not np.isnan(c[key])]
    if not vals:
        return {"mean": float("nan"), "stdev": 0.0, "sem": 0.0, "n": 0}
    mean = statistics.fmean(vals)
    stdev = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": mean, "stdev": stdev,
            "sem": stdev / (len(vals) ** 0.5) if vals else 0.0, "n": len(vals)}


def aggregate(records, sweep: str, axis: str, values):
    out = []
    for value in values:
        entry = {axis: value}
        for arm in (ARM_LOCAL, ARM_BRIDGE):
            cells = [r for r in records
                     if r["sweep"] == sweep and r["arm"] == arm and r[axis] == value]
            if cells:
                entry[arm] = {
                    "exact_match_rate": _stats(cells, "exact_match_rate"),
                    "suffix_token_agreement": _stats(cells, "suffix_token_agreement"),
                    "log10_rejection_attempts": _stats(cells, "log10_rejection_attempts"),
                    "mean_log_p_suffix": _stats(cells, "mean_log_p_suffix"),
                    "ess_fraction": _stats(cells, "ess_fraction"),
                    "wall_time_s": _stats(cells, "wall_time_s"),
                }
        if ARM_BRIDGE in entry and ARM_LOCAL in entry:
            entry["gap_log_p_suffix"] = (
                entry[ARM_BRIDGE]["mean_log_p_suffix"]["mean"]
                - entry[ARM_LOCAL]["mean_log_p_suffix"]["mean"]
            )
            entry["gap_exact_match"] = (
                entry[ARM_BRIDGE]["exact_match_rate"]["mean"]
                - entry[ARM_LOCAL]["exact_match_rate"]["mean"]
            )
            entry["gap_agreement"] = (
                entry[ARM_BRIDGE]["suffix_token_agreement"]["mean"]
                - entry[ARM_LOCAL]["suffix_token_agreement"]["mean"]
            )
        out.append(entry)
    return out


def print_table(summary, axis: str, title: str) -> None:
    print()
    print("=" * 96)
    print(title)
    print("=" * 96)
    print(f"{axis:>10}  {'Arm':<12} {'exact':>7} {'tok agree':>11} "
          f"{'log P(suffix)':>16} {'log10 tries':>12} {'ESS':>6}")
    print("-" * 96)
    for entry in summary:
        for arm in (ARM_LOCAL, ARM_BRIDGE):
            if arm not in entry:
                continue
            a = entry[arm]
            em, lp = a["exact_match_rate"], a["mean_log_p_suffix"]
            ag, tries = a["suffix_token_agreement"], a["log10_rejection_attempts"]
            print(f"{entry[axis]:>10}  {arm:<12} "
                  f"{em['mean']:>7.3f} "
                  f"{ag['mean']:>6.3f}+-{ag['sem']:<4.2f} "
                  f"{lp['mean']:>10.3f}+-{lp['sem']:<5.2f} "
                  f"{tries['mean']:>12.2f} "
                  f"{a['ess_fraction']['mean']:>6.2f}")
        if "gap_log_p_suffix" in entry:
            print(f"{'':>10}  {'-> GAP':<12} {'':>7} {entry['gap_agreement']:>+10.3f} "
                  f"{entry['gap_log_p_suffix']:>+16.3f}  nats")
        print("-" * 96)


# --------------------------------------------------------------------------- #
# Chart
# --------------------------------------------------------------------------- #


def build_chart(by_length, by_particles, path: Path, subtitle: str):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except Exception as exc:
        return f"matplotlib not installed in this venv ({exc})"

    surface, page = "#fcfcfb", "#f9f9f7"
    ink, ink2, muted, grid, base = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=200)
    fig.patch.set_facecolor(page)

    def style(ax, title, xlabel, ylabel, xticks):
        ax.set_facecolor(surface)
        ax.set_title(title, fontsize=12, color=ink, pad=12, loc="left", fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9, color=muted)
        ax.set_ylabel(ylabel, fontsize=9, color=muted)
        ax.tick_params(labelsize=9, colors=muted, length=0)
        ax.yaxis.grid(True, color=grid, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(base)
        ax.set_xticks(xticks)

    def series(ax, summary, axis, metric):
        for arm in (ARM_BRIDGE, ARM_LOCAL):
            xs = [e[axis] for e in summary if arm in e]
            ys = [e[arm][metric]["mean"] for e in summary if arm in e]
            es = [e[arm][metric]["sem"] for e in summary if arm in e]
            ax.errorbar(xs, ys, yerr=es, color=ARM_COLOR[arm], linewidth=2.0,
                        marker="o", markersize=8, capsize=4, zorder=3)

    lengths = [e["bridge_len"] for e in by_length]
    series(axes[0], by_length, "bridge_len", "suffix_token_agreement")
    style(axes[0], "Suffix reachability", "bridge length (tokens)",
          "greedy token agreement  (higher is better)", lengths)
    axes[0].set_ylim(-0.03, 1.03)

    series(axes[1], by_length, "bridge_len", "mean_log_p_suffix")
    style(axes[1], "Ending fit vs bridge length", "bridge length (tokens)",
          "mean log P(suffix)  (higher is better)", lengths)

    if by_particles:
        counts = [e["particles"] for e in by_particles]
        series(axes[2], by_particles, "particles", "mean_log_p_suffix")
        style(axes[2], "Ending fit vs particle count", "particles",
              "mean log P(suffix)  (higher is better)", counts)
        axes[2].set_xscale("log", base=2)
        axes[2].set_xticks(counts)
        axes[2].get_xaxis().set_major_formatter(
            matplotlib.ticker.ScalarFormatter())
    else:
        axes[2].set_facecolor(surface)
        axes[2].text(0.5, 0.5, "particle sweep skipped", transform=axes[2].transAxes,
                     ha="center", va="center", fontsize=11, color=muted)
        axes[2].set_xticks([])
        axes[2].set_yticks([])
        for side in ("top", "right", "left", "bottom"):
            axes[2].spines[side].set_visible(False)

    fig.suptitle("Bridge generation: conditioning on the future",
                 fontsize=15, color=ink, x=0.04, y=0.99, ha="left", fontweight="bold")
    fig.text(0.04, 0.925, subtitle, fontsize=9, color=muted, ha="left")
    fig.legend(
        handles=[Patch(facecolor=ARM_COLOR[a], label=l) for a, l in
                 ((ARM_BRIDGE, "Bridge (SMC, observes suffix)"),
                  (ARM_LOCAL, "LocalFilter (Ollama baseline)"))],
        loc="lower center", ncol=2, frameon=False, fontsize=10,
        bbox_to_anchor=(0.5, 0.0), labelcolor=ink2,
    )
    fig.tight_layout(rect=(0.01, 0.07, 0.99, 0.90))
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Bridge generation: LLaMPPL suffix conditioning vs a prompt-only baseline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model-path", default=DEFAULT_MODEL)
    p.add_argument("--prefix", default=DEFAULT_PREFIX)
    p.add_argument("--suffix", default=DEFAULT_SUFFIX)
    p.add_argument("--instruct", dest="instruct", action="store_true", default=True,
                   help="Name the target ending in the prompt. Applied to BOTH arms, "
                        "so the baseline is as strong as it can honestly be.")
    p.add_argument("--no-instruct", dest="instruct", action="store_false")

    p.add_argument("--lengths", type=int, nargs="+", default=[5, 10, 15, 20],
                   help="Bridge lengths to sweep.")
    p.add_argument("--particles", type=int, default=8,
                   help="Particle count for the bridge-length sweep.")
    p.add_argument("--repeats", type=int, default=15)

    p.add_argument("--particle-sweep", type=int, nargs="*", default=[1, 2, 4, 8, 16],
                   help="Particle counts for the second sweep. Empty to skip.")
    p.add_argument("--particle-sweep-length", type=int, default=10)
    p.add_argument("--particle-repeats", type=int, default=5)

    p.add_argument("--twist", choices=["full", "none"], default="full",
                   help="'full' spreads the suffix evidence across steps so "
                        "resampling can steer; 'none' applies it as a lump sum "
                        "at the end (importance sampling only).")
    p.add_argument("--twist-every", type=int, default=1,
                   help="Evaluate the lookahead every N steps. Raise to trade "
                        "steering quality for speed.")
    p.add_argument("--constraint", choices=["none", "word5"], default="none",
                   help="Optional token constraint on the bridge. 'word5' turns on "
                        "the cached legality masks from experiment #1.")
    p.add_argument("--ess-threshold", type=float, default=0.5)
    p.add_argument("--n-ctx", type=int, default=8192,
                   help="KV cache. Must cover ALL evaluations in one condition, "
                        "lookaheads included -- the script checks this for you.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--text-chars", type=int, default=160)
    p.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    p.add_argument("--csv-name", default="results_csv/bridge_generation_results.csv")
    p.add_argument("--chart", action="store_true")
    p.add_argument("--chart-name", default="figures/archive/bridge_generation.png")
    p.add_argument("--smoke", action="store_true",
                   help="Tiny configuration for a fast sanity check.")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.smoke:
        args.lengths = [5, 10]
        args.repeats = 2
        args.particles = 4
        args.particle_sweep = [1, 4]
        args.particle_repeats = 1

    if not os.path.isfile(args.model_path):
        print(f"GGML weights not found: {args.model_path}", file=sys.stderr)
        return 2

    llp.LLaMAConfig.set_model_path(args.model_path)
    llp.LLaMAConfig.set_n_ctx(args.n_ctx)

    prompt = args.prefix
    if args.instruct:
        prompt = (f'Write a passage that ends with the words: "{args.suffix.strip()}"\n'
                  f"{args.prefix}")

    print("=" * 96)
    print("Bridge generation -- conditioning on the future")
    print("=" * 96)
    print(f"  model      : {Path(args.model_path).name}")
    print(f"  prefix     : {args.prefix!r}")
    print(f"  suffix     : {args.suffix!r}")
    print(f"  instruct   : {args.instruct} (identical prompt for both arms)")
    print(f"  twist      : {args.twist} (every {args.twist_every} step(s))")
    print(f"  constraint : {args.constraint}")
    print(f"  lengths    : {args.lengths}  particles={args.particles}  "
          f"repeats={args.repeats}")
    print(f"  particles  : {args.particle_sweep} @ len={args.particle_sweep_length}  "
          f"repeats={args.particle_repeats}")

    init_start = time.perf_counter()
    warm = BridgeModel(SharedState([], [], "", "none"), prompt, 1)
    vocab_strs = [str(t) for t in warm.vocab()]
    suffix_tokens = warm.llama.tokenize(args.suffix)
    suffix_ids = [t.token_id for t in suffix_tokens]
    prompt_len = len(warm.llama.tokenize(prompt))
    try:
        llama_cpp.llama_free(warm.llama.ctx)
    except Exception:
        pass
    del warm
    init_time = time.perf_counter() - init_start

    shared = SharedState(vocab_strs, suffix_ids, args.suffix, args.constraint)
    print(f"  suffix     : {len(suffix_ids)} tokens "
          f"{[str(t) for t in suffix_tokens]}")
    print(f"  model load : {init_time:.2f}s")

    # KV preflight -- eval() raises mid-run otherwise, losing the whole sweep.
    worst = max(
        [kv_budget(max(args.lengths), args.particles, len(suffix_ids), prompt_len,
                   args.twist, args.twist_every)]
        + ([kv_budget(args.particle_sweep_length, max(args.particle_sweep),
                      len(suffix_ids), prompt_len, args.twist, args.twist_every)]
           if args.particle_sweep else [])
    )
    print(f"  KV needed  : ~{worst} slots (n_ctx={args.n_ctx})")
    if worst >= args.n_ctx:
        print(f"\nERROR: n_ctx={args.n_ctx} is too small; need ~{worst}. "
              f"Re-run with --n-ctx {1 << (worst.bit_length() + 1)} "
              f"(or lower --particles / --lengths / raise --twist-every).",
              file=sys.stderr)
        return 2
    print("=" * 96 + "\n")

    records = []
    total_start = time.perf_counter()

    # -- sweep 1: bridge length ------------------------------------------- #
    print("Sweep 1/2: bridge length\n" + "-" * 96)
    for length in args.lengths:
        for repeat in range(args.repeats):
            for arm in (ARM_LOCAL, ARM_BRIDGE):
                print(f"  len={length:<3} rep={repeat:<3} {arm:<12}", end="", flush=True)
                rec = run_condition(arm, length, args.particles, repeat, args,
                                    shared, prompt)
                rec["sweep"] = "length"
                records.append(rec)
                print(f"  match={rec['exact_match_rate']:.2f}"
                      f"  logP={rec['mean_log_p_suffix']:+8.3f}"
                      f"  ESS={rec['ess']:.1f}  {rec['wall_time_s']:.1f}s")
                emit({"ok": True, "engine": "llamppl-bridge",
                      "record": rec, "partial": True})

    # -- sweep 2: particle count ------------------------------------------ #
    if args.particle_sweep:
        print("\nSweep 2/2: particle count\n" + "-" * 96)
        for count in args.particle_sweep:
            for repeat in range(args.particle_repeats):
                for arm in (ARM_LOCAL, ARM_BRIDGE):
                    print(f"  K={count:<4} rep={repeat:<3} {arm:<12}", end="", flush=True)
                    rec = run_condition(arm, args.particle_sweep_length, count,
                                        repeat, args, shared, prompt)
                    rec["sweep"] = "particles"
                    records.append(rec)
                    print(f"  match={rec['exact_match_rate']:.2f}"
                          f"  logP={rec['mean_log_p_suffix']:+8.3f}"
                          f"  ESS={rec['ess']:.1f}  {rec['wall_time_s']:.1f}s")
                    emit({"ok": True, "engine": "llamppl-bridge",
                          "record": rec, "partial": True})

    total_wall = time.perf_counter() - total_start

    by_length = aggregate(records, "length", "bridge_len", args.lengths)
    by_particles = (aggregate(records, "particles", "particles", args.particle_sweep)
                    if args.particle_sweep else [])

    print_table(by_length, "bridge_len", "SWEEP 1 -- bridge length "
                f"(K={args.particles}, {args.repeats} repeats, +-SEM)")
    if by_particles:
        print_table(by_particles, "particles", "SWEEP 2 -- particle count "
                    f"(len={args.particle_sweep_length}, {args.particle_repeats} repeats, +-SEM)")

    print(f"\nmask builds: {shared.mask_builds}"
          f"   (constraint={args.constraint})")

    out_dir = Path(args.output_dir)
    csv_path = out_dir / args.csv_name
    write_csv(records, csv_path)
    print(f"\nCSV   -> {csv_path}")

    if args.chart:
        subtitle = (f"{Path(args.model_path).name} | suffix {len(suffix_ids)} tokens | "
                    f"twist={args.twist} | {args.repeats}/{args.particle_repeats} repeats | "
                    f"error bars = SEM")
        err = build_chart(by_length, by_particles, out_dir / args.chart_name, subtitle)
        print(f"CHART -> {'skipped: ' + err if err else out_dir / args.chart_name}")

    emit({
        "ok": True,
        "engine": "llamppl-bridge",
        "model": Path(args.model_path).name,
        "init_time_s": init_time,
        "generation_time_s": total_wall,
        "output_tokens": int(sum(r["bridge_len"] * r["particles"] for r in records)),
        "token_source": "llamppl.step_count",
        "output_text": records[-1]["bridge_text"] if records else "",
        "experiment": "bridge_generation",
        "prefix": args.prefix,
        "suffix": args.suffix,
        "suffix_tokens": len(suffix_ids),
        "twist": args.twist,
        "constraint": args.constraint,
        "summary_by_length": by_length,
        "summary_by_particles": by_particles,
        "records": records,
    })
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
