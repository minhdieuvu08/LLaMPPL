#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
multi_prompt_bridge_sweep.py
============================

Does the bridge-generation gap generalize, or is it a property of one ending?

Experiment #3 measured a single prefix/suffix pair ("the storm finally took
it.") and found the Bridge-vs-LocalFilter gap WIDENS with bridge length
(+6.51 -> +10.40 nats from length 5 to 20). That was the top open item in the
research log: the trend was solid, but the magnitude could easily have been a
property of that one ending.

This script re-runs the same comparison across four registers -- narrative,
technical reasoning, dialogue, instructional -- at several bridge lengths, and
reports both the gap at each length and the COMPOUNDING DELTA (gap at the
longest length minus gap at the shortest). If compounding is real, every prompt
should show a positive delta.

Everything that does the actual work is imported from bridge_generation.py --
BridgeModel, LocalFilter, SharedState (with __deepcopy__ -> self), the mask
cache, and run_condition (with the llama_free-in-finally leak fix). Importing
rather than copying guarantees those fixes cannot drift out of sync.

Outputs (all NEW files -- nothing from experiment #3 is touched)
---------------------------------------------------------------
  results_csv/multi_prompt_bridge_results.csv
  figures/archive/multi_prompt_bridge_comparison.png
  @@BENCHMARK_JSON@@ marker lines

Run
---
  ~/Projects/llamppl/llamppl_env/bin/python \
      ~/Projects/llamppl/experiments/multi_prompt_bridge_sweep.py --chart

  # fast sanity pass (~2 min):
  ... multi_prompt_bridge_sweep.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bridge_generation as bg  # noqa: E402  (needs HERE on sys.path first)

import llamppl as llp  # noqa: E402
from llamppl import llama_cpp  # noqa: E402

MARKER = bg.MARKER
ARM_LOCAL, ARM_BRIDGE = bg.ARM_LOCAL, bg.ARM_BRIDGE

# --------------------------------------------------------------------------- #
# The prompt set
# --------------------------------------------------------------------------- #
# Four registers. `narrative` is the exact pair from experiment #3 and acts as
# the control: if the harness is sound it must reproduce those numbers.

PROMPTS = [
    {
        "key": "narrative",
        "label": "Narrative",
        "prefix": " The old lighthouse had stood for a hundred years, but",
        "suffix": " the storm finally took it.",
    },
    {
        "key": "technical",
        "label": "Technical",
        "prefix": " To compute the gradient of the loss with respect to the weights, we first",
        "suffix": " apply the chain rule.",
    },
    {
        "key": "dialogue",
        "label": "Dialogue",
        "prefix": " She looked straight at him and said that after everything that had happened, she",
        "suffix": " could not forgive him.",
    },
    {
        "key": "instructional",
        "label": "Instructional",
        "prefix": " Preheat the oven, combine the dry ingredients in a large bowl, and then",
        "suffix": " bake for thirty minutes.",
    },
]

# Categorical slots 1-4. Prompts are a new entity family, so they get their own
# slots; the ARM colors (orange/blue) stay exactly as in every earlier chart.
PROMPT_COLOR = {
    "narrative": "#2a78d6",
    "technical": "#eb6834",
    "dialogue": "#1baf7a",
    "instructional": "#eda100",
}
# Markers double as secondary encoding so identity is never carried by hue alone.
PROMPT_MARKER = {"narrative": "o", "technical": "s", "dialogue": "^", "instructional": "D"}

SURFACE, PAGE = "#fcfcfb", "#f9f9f7"
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

CSV_FIELDS = [
    "prompt_key", "prompt_label", "sweep", "arm", "bridge_len", "particles",
    "repeat", "twist", "exact_match_rate", "exact_match_any",
    "suffix_token_agreement", "log10_rejection_attempts", "mean_log_p_suffix",
    "best_log_p_suffix", "ess", "ess_fraction", "dead_ends", "wall_time_s",
    "bridge_text",
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def build_prompt(spec: dict, instruct: bool) -> str:
    if not instruct:
        return spec["prefix"]
    return (f'Write a passage that ends with the words: "{spec["suffix"].strip()}"\n'
            f'{spec["prefix"]}')


def probe_model(prompt: str, suffix: str):
    """One throwaway model to read the vocab and tokenize. Frees its own context."""
    warm = bg.BridgeModel(bg.SharedState([], [], "", "none"), prompt, 1)
    try:
        vocab_strs = [str(t) for t in warm.vocab()]
        suffix_ids = [t.token_id for t in warm.llama.tokenize(suffix)]
        prompt_len = len(warm.llama.tokenize(prompt))
        return vocab_strs, suffix_ids, prompt_len
    finally:
        try:
            llama_cpp.llama_free(warm.llama.ctx)
        except Exception:
            pass


def summarize(cells, key):
    vals = [c[key] for c in cells if not (isinstance(c[key], float) and math.isnan(c[key]))]
    if not vals:
        return {"mean": float("nan"), "sem": 0.0, "n": 0}
    mean = statistics.fmean(vals)
    stdev = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": mean, "sem": stdev / math.sqrt(len(vals)), "n": len(vals)}


def aggregate(records, lengths):
    """{prompt_key: {length: {arm: stats, 'gap': float}}, ...} plus compounding."""
    out = {}
    for spec in PROMPTS:
        key = spec["key"]
        rows = [r for r in records if r["prompt_key"] == key]
        if not rows:
            continue
        per_len = {}
        for length in lengths:
            entry = {}
            for arm in (ARM_LOCAL, ARM_BRIDGE):
                cells = [r for r in rows if r["bridge_len"] == length and r["arm"] == arm]
                if cells:
                    entry[arm] = {
                        "mean_log_p_suffix": summarize(cells, "mean_log_p_suffix"),
                        "suffix_token_agreement": summarize(cells, "suffix_token_agreement"),
                        "log10_rejection_attempts": summarize(cells, "log10_rejection_attempts"),
                        "ess_fraction": summarize(cells, "ess_fraction"),
                    }
            if ARM_BRIDGE in entry and ARM_LOCAL in entry:
                entry["gap"] = (entry[ARM_BRIDGE]["mean_log_p_suffix"]["mean"]
                                - entry[ARM_LOCAL]["mean_log_p_suffix"]["mean"])
            per_len[length] = entry
        gaps = {l: per_len[l]["gap"] for l in lengths
                if l in per_len and "gap" in per_len[l]}
        out[key] = {
            "label": spec["label"],
            "suffix": spec["suffix"],
            "by_length": per_len,
            "gaps": gaps,
            "compounding_delta": (gaps[max(gaps)] - gaps[min(gaps)]) if len(gaps) > 1 else None,
        }
    return out


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def print_report(summary, lengths, repeats):
    print()
    print("=" * 100)
    print(f"MULTI-PROMPT BRIDGE SWEEP  ({repeats} repeats, +-SEM)")
    print("=" * 100)

    for key, data in summary.items():
        print(f"\n{data['label']}   suffix={data['suffix']!r}")
        print("-" * 100)
        print(f"{'len':>5}  {'LocalFilter':>18} {'Bridge':>18} {'gap':>9} "
              f"{'log10 tries A->B':>20}")
        print("-" * 100)
        for length in lengths:
            entry = data["by_length"].get(length, {})
            if ARM_LOCAL not in entry or ARM_BRIDGE not in entry:
                continue
            a, b = entry[ARM_LOCAL], entry[ARM_BRIDGE]
            print(f"{length:>5}  "
                  f"{a['mean_log_p_suffix']['mean']:>11.2f}+-{a['mean_log_p_suffix']['sem']:<5.2f} "
                  f"{b['mean_log_p_suffix']['mean']:>11.2f}+-{b['mean_log_p_suffix']['sem']:<5.2f} "
                  f"{entry['gap']:>+9.2f} "
                  f"{a['log10_rejection_attempts']['mean']:>9.2f} ->"
                  f"{b['log10_rejection_attempts']['mean']:>8.2f}")
        if data["compounding_delta"] is not None:
            lo, hi = min(data["gaps"]), max(data["gaps"])
            print(f"{'':>5}  compounding delta (gap@{hi} - gap@{lo}) = "
                  f"{data['compounding_delta']:+.2f} nats")

    print("\n" + "=" * 100)
    print("GENERALIZATION SUMMARY")
    print("=" * 100)
    print(f"{'prompt':<16} " + " ".join(f"{'gap@'+str(l):>9}" for l in lengths)
          + f" {'compounding':>13}")
    print("-" * 100)
    deltas = []
    for key, data in summary.items():
        cells = " ".join(
            f"{data['gaps'].get(l, float('nan')):>+9.2f}" for l in lengths)
        delta = data["compounding_delta"]
        if delta is not None:
            deltas.append(delta)
        print(f"{data['label']:<16} {cells} "
              f"{(f'{delta:+.2f}' if delta is not None else 'n/a'):>13}")
    print("-" * 100)
    if deltas:
        positive = sum(1 for d in deltas if d > 0)
        print(f"compounding positive in {positive}/{len(deltas)} prompts; "
              f"mean delta {statistics.fmean(deltas):+.2f} nats "
              f"(range {min(deltas):+.2f} to {max(deltas):+.2f})")
    print()


def write_csv(records, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = dict(record)
            for k, v in row.items():
                if isinstance(v, float):
                    row[k] = round(v, 5)
            writer.writerow(row)


def build_chart(summary, lengths, path: Path, subtitle: str):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
    except Exception as exc:
        return f"matplotlib unavailable ({exc})"

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=200)
    fig.patch.set_facecolor(PAGE)

    def style(ax, title, xlabel, ylabel):
        ax.set_facecolor(SURFACE)
        ax.set_title(title, fontsize=12.5, color=INK, pad=14, loc="left", fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9.5, color=MUTED)
        ax.set_ylabel(ylabel, fontsize=9.5, color=MUTED)
        ax.tick_params(labelsize=9, colors=MUTED, length=0)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(BASE)

    # -- Panel A: gap vs bridge length, one line per prompt ------------------ #
    ax = axes[0]
    for key, data in summary.items():
        xs = [l for l in lengths if l in data["gaps"]]
        ys = [data["gaps"][l] for l in xs]
        ax.plot(xs, ys, color=PROMPT_COLOR[key], linewidth=2.0,
                marker=PROMPT_MARKER[key], markersize=8, zorder=3,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.axhline(0, color=BASE, linewidth=0.8, zorder=2)
    style(ax, "A  Does the gap compound?", "bridge length (tokens)",
          "Bridge - LocalFilter  (nats, higher = bigger advantage)")
    ax.set_xticks(lengths)

    # -- Panel B: grouped bars at the longest length, colored BY ARM --------- #
    longest = max(lengths)
    ax = axes[1]
    keys = list(summary.keys())
    xs = np.arange(len(keys))
    width = 0.34
    for offset, arm, color in ((-width / 2, ARM_LOCAL, "#eb6834"),
                               (width / 2, ARM_BRIDGE, "#2a78d6")):
        means, sems = [], []
        for key in keys:
            entry = summary[key]["by_length"].get(longest, {})
            stat = entry.get(arm, {}).get("mean_log_p_suffix", {"mean": float("nan"), "sem": 0.0})
            means.append(stat["mean"])
            sems.append(stat["sem"])
        ax.bar(xs + offset, means, width=width, color=color, edgecolor=SURFACE,
               linewidth=2.0, zorder=3)
        ax.errorbar(xs + offset, means, yerr=sems, fmt="none", ecolor=INK2,
                    elinewidth=1.3, capsize=4, zorder=4)
        for x, mean in zip(xs + offset, means):
            if not math.isnan(mean):
                ax.annotate(f"{mean:.1f}", xy=(x, mean), xytext=(0, -13),
                            textcoords="offset points", ha="center", va="top",
                            fontsize=9, color=INK2, fontweight="bold")
    ax.axhline(0, color=BASE, linewidth=0.8, zorder=2)
    finite = [summary[k]["by_length"].get(longest, {}).get(a, {})
              .get("mean_log_p_suffix", {}).get("mean", float("nan"))
              for k in keys for a in (ARM_LOCAL, ARM_BRIDGE)]
    finite = [v for v in finite if not math.isnan(v)]
    if finite:
        ax.set_ylim(min(finite) * 1.30, 0)
    style(ax, f"B  Ending fit at bridge length {longest}", "",
          "mean log P(suffix)  (higher / shorter bar = better)")
    ax.set_xticks(xs)
    ax.set_xticklabels([summary[k]["label"] for k in keys], fontsize=10, color=INK2)

    handles_a = [Line2D([], [], color=PROMPT_COLOR[k], marker=PROMPT_MARKER[k],
                        markersize=8, linewidth=2.0, label=summary[k]["label"])
                 for k in keys]
    handles_b = [Patch(facecolor="#eb6834", label="LocalFilter (Ollama baseline)"),
                 Patch(facecolor="#2a78d6", label="Bridge (SMC, observes suffix)")]
    axes[0].legend(handles=handles_a, frameon=False, fontsize=9,
                   labelcolor=INK2, loc="upper left")
    fig.legend(handles=handles_b, loc="lower center", ncol=2, frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, 0.0), labelcolor=INK2)

    fig.suptitle("Does the bridge-generation gap generalize across registers?",
                 fontsize=15, color=INK, x=0.035, y=0.985, ha="left", fontweight="bold")
    fig.text(0.035, 0.918, subtitle, fontsize=9.5, color=MUTED, ha="left")
    fig.tight_layout(rect=(0.01, 0.06, 0.99, 0.90))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def emit(payload):
    sys.stdout.write("\n" + MARKER + json.dumps(payload) + "\n")
    sys.stdout.flush()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Test whether the bridge gap generalizes across prompt registers.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model-path", default=bg.DEFAULT_MODEL)
    p.add_argument("--lengths", type=int, nargs="+", default=[5, 10, 20])
    p.add_argument("--particles", type=int, default=8)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--twist", choices=["full", "none"], default="full")
    p.add_argument("--twist-every", type=int, default=1)
    p.add_argument("--constraint", choices=["none", "word5"], default="none")
    p.add_argument("--ess-threshold", type=float, default=0.5)
    p.add_argument("--n-ctx", type=int, default=8192)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--instruct", dest="instruct", action="store_true", default=True)
    p.add_argument("--no-instruct", dest="instruct", action="store_false")
    p.add_argument("--text-chars", type=int, default=160)
    p.add_argument("--output-dir", default=str(HERE))
    p.add_argument("--csv-name", default="results_csv/multi_prompt_bridge_results.csv")
    p.add_argument("--chart", action="store_true")
    p.add_argument("--chart-name", default="figures/archive/multi_prompt_bridge_comparison.png")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    if args.smoke:
        args.lengths = [5, 10]
        args.repeats = 2
        args.particles = 4

    if not Path(args.model_path).is_file():
        print(f"GGML weights not found: {args.model_path}", file=sys.stderr)
        return 2

    llp.LLaMAConfig.set_model_path(args.model_path)
    llp.LLaMAConfig.set_n_ctx(args.n_ctx)

    print("=" * 100)
    print("Multi-prompt bridge sweep -- does the gap generalize?")
    print("=" * 100)
    print(f"  model      : {Path(args.model_path).name}")
    print(f"  prompts    : {len(PROMPTS)}  ({', '.join(s['label'] for s in PROMPTS)})")
    print(f"  lengths    : {args.lengths}   particles={args.particles}   "
          f"repeats={args.repeats}")
    print(f"  twist      : {args.twist} (every {args.twist_every})   "
          f"constraint={args.constraint}")

    # Per-prompt setup, then the KV preflight against the worst case.
    setups = {}
    init_start = time.perf_counter()
    for index, spec in enumerate(PROMPTS):
        prompt = build_prompt(spec, args.instruct)
        vocab_strs, suffix_ids, prompt_len = probe_model(prompt, spec["suffix"])
        shared = bg.SharedState(vocab_strs, suffix_ids, spec["suffix"], args.constraint)
        setups[spec["key"]] = {"spec": spec, "prompt": prompt, "shared": shared,
                               "prompt_len": prompt_len, "index": index}
        print(f"    {spec['label']:<14} suffix={len(suffix_ids)} tok  "
              f"prompt={prompt_len} tok")
    init_time = time.perf_counter() - init_start

    worst = max(
        bg.kv_budget(max(args.lengths), args.particles, len(s["shared"].suffix_ids),
                     s["prompt_len"], args.twist, args.twist_every)
        for s in setups.values())
    print(f"  KV needed  : ~{worst} slots (n_ctx={args.n_ctx})")
    if worst >= args.n_ctx:
        print(f"\nERROR: n_ctx={args.n_ctx} too small; need ~{worst}. "
              f"Re-run with --n-ctx {1 << (worst.bit_length() + 1)}.", file=sys.stderr)
        return 2
    print("=" * 100 + "\n")

    records = []
    total_start = time.perf_counter()

    for key, setup in setups.items():
        spec = setup["spec"]
        print(f">>> {spec['label']}")
        for length in args.lengths:
            for repeat in range(args.repeats):
                for arm in (ARM_LOCAL, ARM_BRIDGE):
                    # Offset the seed per prompt so the four prompts are not all
                    # driven by the same random stream.
                    run_args = SimpleNamespace(
                        twist=args.twist, twist_every=args.twist_every,
                        ess_threshold=args.ess_threshold, text_chars=args.text_chars,
                        seed=args.seed + 100_000 * setup["index"],
                    )
                    print(f"  len={length:<3} rep={repeat:<3} {arm:<12}",
                          end="", flush=True)
                    rec = bg.run_condition(arm, length, args.particles, repeat,
                                           run_args, setup["shared"], setup["prompt"])
                    rec["prompt_key"] = key
                    rec["prompt_label"] = spec["label"]
                    rec["sweep"] = "multi_prompt"
                    records.append(rec)
                    print(f"  logP={rec['mean_log_p_suffix']:+8.3f}"
                          f"  agree={rec['suffix_token_agreement']:.2f}"
                          f"  {rec['wall_time_s']:.1f}s")
                    emit({"ok": True, "engine": "llamppl-bridge-multi",
                          "record": rec, "partial": True})

    total_wall = time.perf_counter() - total_start
    summary = aggregate(records, args.lengths)
    print_report(summary, args.lengths, args.repeats)

    out_dir = Path(args.output_dir)
    csv_path = out_dir / args.csv_name
    write_csv(records, csv_path)
    print(f"CSV   -> {csv_path}")

    if args.chart:
        subtitle = (f"{Path(args.model_path).name} | K={args.particles} particles | "
                    f"twist={args.twist} | {args.repeats} repeats | error bars = SEM")
        err = build_chart(summary, args.lengths,
                          out_dir / args.chart_name, subtitle)
        print(f"CHART -> {'skipped: ' + err if err else out_dir / args.chart_name}")
    print(f"TOTAL -> {total_wall / 60:.1f} min")

    emit({
        "ok": True,
        "engine": "llamppl-bridge-multi",
        "model": Path(args.model_path).name,
        "init_time_s": init_time,
        "generation_time_s": total_wall,
        "output_tokens": int(sum(r["bridge_len"] * r["particles"] for r in records)),
        "token_source": "llamppl.step_count",
        "output_text": records[-1]["bridge_text"] if records else "",
        "experiment": "multi_prompt_bridge_sweep",
        "prompts": [{"key": s["key"], "label": s["label"],
                     "prefix": s["prefix"], "suffix": s["suffix"]} for s in PROMPTS],
        "lengths": args.lengths,
        "summary": {k: {"label": v["label"], "gaps": v["gaps"],
                        "compounding_delta": v["compounding_delta"]}
                    for k, v in summary.items()},
        "records": records,
    })
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
