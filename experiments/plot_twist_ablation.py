#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_twist_ablation.py
======================

Bar chart of the twist ablation at a fixed bridge length:

    LocalFilter                  -- Ollama baseline, suffix never observed
    Bridge (twist none)          -- suffix observed as a lump sum at the last step
    Bridge (twist full)          -- suffix evidence telescoped across every step

Panel A: mean log P(suffix)               (higher / shorter bar = better)
Panel B: mean log10(rejection attempts)   (lower = cheaper)

Panel B is a linear rescale of Panel A (-logP / ln 10), shown because "how many
rejection-sampling tries would this ending need" is the interpretable unit.

Run
---
  ~/Projects/llamppl/llamppl_env/bin/python \
      ~/Projects/llamppl/experiments/plot_twist_ablation.py
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

# Colors follow the ENTITY, matching the other charts in this series:
# LocalFilter stays orange and Bridge-full stays blue, so nothing a reader has
# already learned gets repainted. The lump-sum variant is a new entity and takes
# the next free categorical slot (aqua).
SERIES = [
    ("LocalFilter", "LocalFilter\n(Ollama baseline)", "#eb6834"),
    ("BridgeNone", "Bridge\n(lump sum)", "#1baf7a"),
    ("BridgeFull", "Bridge\n(incremental)", "#2a78d6"),
]

SURFACE, PAGE = "#fcfcfb", "#f9f9f7"
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def load(path: Path, bridge_len: int, arm: str, sweep: str | None):
    """Per-repeat rows for one arm at one bridge length."""
    if not path.is_file():
        sys.exit(f"missing input: {path}")
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["bridge_len"]) != bridge_len or row["arm"] != arm:
                continue
            if sweep is not None and row.get("sweep") != sweep:
                continue
            try:
                logp = float(row["mean_log_p_suffix"])
                tries = float(row["log10_rejection_attempts"])
            except (KeyError, ValueError):
                continue
            if math.isnan(logp):
                continue
            rows.append({"log_p": logp, "log10_tries": tries, "twist": row.get("twist", "")})
    return rows


def summarize(rows, key):
    vals = [r[key] for r in rows]
    if not vals:
        return {"mean": float("nan"), "sem": 0.0, "n": 0}
    mean = statistics.fmean(vals)
    stdev = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": mean, "sem": stdev / math.sqrt(len(vals)), "n": len(vals)}


def human_attempts(log10v: float) -> str:
    """10^7.97 -> '93M'. Makes the cost gap legible at a glance."""
    if math.isnan(log10v):
        return "n/a"
    value = 10.0 ** log10v
    for limit, div, suffix in (
        (1e3, 1, ""), (1e6, 1e3, "K"), (1e9, 1e6, "M"),
        (1e12, 1e9, "B"), (1e15, 1e12, "T"),
    ):
        if value < limit:
            scaled = value / div
            return f"{scaled:.0f}{suffix}" if scaled >= 10 or not suffix else f"{scaled:.1f}{suffix}"
    return f"1e{log10v:.1f}"


def style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=12.5, color=INK, pad=14, loc="left", fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=9.5, color=MUTED)
    ax.tick_params(axis="y", labelsize=9, colors=MUTED, length=0)
    ax.tick_params(axis="x", labelsize=10, colors=INK2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.spines["bottom"].set_linewidth(0.8)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--main-csv", default=str(HERE / "bridge_generation_results.csv"))
    p.add_argument("--ablation-csv", default=str(HERE / "bridge_twist_none_results.csv"))
    p.add_argument("--bridge-len", type=int, default=15)
    p.add_argument("--out", default=str(HERE / "figures" / "archive" / "bridge_twist_ablation.png"))
    args = p.parse_args(argv)

    main_csv, abl_csv = Path(args.main_csv), Path(args.ablation_csv)
    L = args.bridge_len

    data = {
        "LocalFilter": load(main_csv, L, "LocalFilter", sweep="length"),
        "BridgeFull": load(main_csv, L, "Bridge", sweep="length"),
        "BridgeNone": load(abl_csv, L, "Bridge", sweep=None),
    }

    for key, rows in data.items():
        if not rows:
            sys.exit(f"no rows found for {key} at bridge_len={L}")

    # Consistency check: the ablation run re-ran LocalFilter with the same seeds,
    # so it must reproduce the main run. If it does not, the two CSVs came from
    # different configurations and should not be plotted together.
    control = load(abl_csv, L, "LocalFilter", sweep=None)
    if control:
        a = summarize(data["LocalFilter"], "log_p")["mean"]
        b = summarize(control, "log_p")["mean"]
        status = "match" if abs(a - b) < 1e-6 else f"DIFFER by {abs(a - b):.4f}"
        print(f"LocalFilter control across the two CSVs: {a:.4f} vs {b:.4f}  -> {status}")
        if abs(a - b) >= 1e-6:
            print("  WARNING: the runs are not directly comparable.", file=sys.stderr)

    stats = {k: {"log_p": summarize(v, "log_p"),
                 "log10_tries": summarize(v, "log10_tries")} for k, v in data.items()}

    print(f"\nTwist ablation @ bridge length {L}")
    print("-" * 74)
    print(f"{'variant':<24} {'n':>3} {'log P(suffix)':>18} {'log10 tries':>13} {'attempts':>10}")
    print("-" * 74)
    for key, label, _ in SERIES:
        s = stats[key]
        print(f"{label.replace(chr(10), ' '):<24} {s['log_p']['n']:>3} "
              f"{s['log_p']['mean']:>10.3f}+-{s['log_p']['sem']:<5.2f} "
              f"{s['log10_tries']['mean']:>13.2f} "
              f"{human_attempts(s['log10_tries']['mean']):>10}")
    print("-" * 74)
    gain = stats["BridgeFull"]["log_p"]["mean"] - stats["BridgeNone"]["log_p"]["mean"]
    total = stats["BridgeFull"]["log_p"]["mean"] - stats["LocalFilter"]["log_p"]["mean"]
    print(f"incremental over lump sum : {gain:+.3f} nats "
          f"({gain / total * 100:.0f}% of the {total:+.3f} nat total)")

    # ---------------------------------------------------------------- figure #
    labels = [label for _, label, _ in SERIES]
    colors = [color for _, _, color in SERIES]
    xs = range(len(SERIES))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0), dpi=200)
    fig.patch.set_facecolor(PAGE)

    # -- Panel A: log P(suffix). Values are negative, so bars hang below zero;
    #    a shorter bar is a better-fitting ending.
    ax = axes[0]
    means = [stats[k]["log_p"]["mean"] for k, _, _ in SERIES]
    sems = [stats[k]["log_p"]["sem"] for k, _, _ in SERIES]
    ax.bar(xs, means, width=0.5, color=colors, edgecolor=SURFACE, linewidth=2.0, zorder=3)
    ax.errorbar(xs, means, yerr=sems, fmt="none", ecolor=INK2,
                elinewidth=1.4, capsize=5, zorder=4)
    for x, mean, sem in zip(xs, means, sems):
        ax.annotate(f"{mean:.2f}", xy=(x, mean - sem), xytext=(0, -7),
                    textcoords="offset points", ha="center", va="top",
                    fontsize=10.5, color=INK2, fontweight="bold")
    ax.axhline(0, color=BASE, linewidth=0.8, zorder=2)
    lo = min(m - s for m, s in zip(means, sems))
    ax.set_ylim(lo * 1.22, 0)
    style(ax, "A  Ending fit", "mean log P(suffix)   (higher / shorter bar = better)")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)

    # -- Panel B: rejection-sampling cost.
    ax = axes[1]
    means_b = [stats[k]["log10_tries"]["mean"] for k, _, _ in SERIES]
    sems_b = [stats[k]["log10_tries"]["sem"] for k, _, _ in SERIES]
    ax.bar(xs, means_b, width=0.5, color=colors, edgecolor=SURFACE,
           linewidth=2.0, zorder=3)
    ax.errorbar(xs, means_b, yerr=sems_b, fmt="none", ecolor=INK2,
                elinewidth=1.4, capsize=5, zorder=4)
    for x, mean, sem in zip(xs, means_b, sems_b):
        ax.annotate(f"{mean:.2f}\n~{human_attempts(mean)} tries",
                    xy=(x, mean + sem), xytext=(0, 7), textcoords="offset points",
                    ha="center", va="bottom", fontsize=10, color=INK2,
                    fontweight="bold", linespacing=1.4)
    ax.set_ylim(0, max(m + s for m, s in zip(means_b, sems_b)) * 1.30)
    style(ax, "B  Rejection-sampling cost", "mean log10(attempts)   (lower = cheaper)")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)

    fig.suptitle("Twist ablation: when the suffix evidence arrives",
                 fontsize=15, color=INK, x=0.045, y=0.985, ha="left", fontweight="bold")
    n = stats["BridgeFull"]["log_p"]["n"]
    fig.text(0.045, 0.918,
             f"tinyllama-1.1b-chat-q4_0 | bridge length {L} | K=8 particles | "
             f"{n} repeats | error bars = SEM",
             fontsize=9.5, color=MUTED, ha="left")

    fig.tight_layout(rect=(0.01, 0.02, 0.99, 0.90))
    out = Path(args.out)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nCHART -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
