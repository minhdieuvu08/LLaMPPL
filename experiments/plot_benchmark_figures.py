#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_benchmark_figures.py
=========================

Benchmark figures. Reads only committed result files -- runs no model.

  Figure 1  Ground truth: KL(q_local || p_exact) vs horizon.
            Panel A  the benchmark prompt, T=10/20/30, with the linear
                     accumulation fit and T=30 marked as a LOWER BOUND.
            Panel B  the exact T=2 ggml oracle vs the estimator, which is the
                     validation that licenses panel A.

  Figure 2  The depth trap: min log Z by horizon, and the paired SMC-minus-
            LocalFilter gap, from the n=30 benchmark.

A note on Figure 1 panel A
--------------------------
The T=2 exact values were computed on SHORT oracle prompts; T=10/20/30 were
estimated on the benchmark prompt. They are different conditioning contexts, and
KL is strongly context-dependent (the four T=2 prompts alone span 0.006-0.227
nats). Drawing one curve through all four horizons would assert a continuity
that was never measured, so the T=2 results appear in their own panel, as the
method's ground-truth anchor rather than as the left end of the trajectory.
Closing that gap needs an exact T=2 oracle on the benchmark prompt -- ~22.8k
forward passes, about 3.5 minutes -- which has not been run.

Inputs
------
  experiments/results_json/mc_estimator_results.json
  experiments/results_json/exact_oracle_ggml_t2_*.json
  experiments/results_csv/constrained_decoding_results.csv

Outputs
-------
  experiments/figures/figure1_ground_truth.{png,pdf}
  experiments/figures/figure2_depth_trap.{png,pdf}

Run
---
  ./llamppl_env/bin/python experiments/plot_benchmark_figures.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from constrained_decoding_bias import (  # noqa: E402
    bootstrap_ci, paired_bootstrap_ci, wilcoxon_signed_rank,
    ARM_LOCAL, ARM_SMC,
)

HERE = Path(__file__).resolve().parent
FIGDIR = HERE / "figures"

# Categorical pair, checked with an OKLab + dichromat-simulation validator:
# normal-vision dE 33.6 (floor 15); deuteranopia 46.7, protanopia 24.4,
# tritanopia 30.3 (target 8). Same hues as the existing benchmark figures so the
# arms keep one identity across the benchmark figures.
C_SMC = "#2a78d6"
C_LOCAL = "#eb6834"
ARM_COLOR = {ARM_SMC: C_SMC, ARM_LOCAL: C_LOCAL}

PAGE, SURFACE = "#f9f9f7", "#fcfcfb"
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def style(ax, title, xlabel, ylabel, xticks=None):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=11.5, color=INK, pad=11, loc="left",
                 fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.tick_params(labelsize=9, colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    if xticks is not None:
        ax.set_xticks(xticks)


def save(fig, stem):
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        p = FIGDIR / f"{stem}.{ext}"
        fig.savefig(p, facecolor=fig.get_facecolor(), dpi=300,
                    bbox_inches="tight")
        print(f"  -> {p}")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def load_mc():
    d = json.loads((HERE / "results_json" / "mc_estimator_results.json").read_text())
    return sorted(d["records"], key=lambda r: r["T"])


def load_exact_t2():
    rows = []
    for f in sorted((HERE / "results_json").glob("exact_oracle_ggml_t2_*.json")):
        d = json.loads(f.read_text())
        rows.append({
            "prompt": d["args"]["prompt"],
            "control": bool(d["args"]["no_constraint"]),
            "kl": d["summary"]["kl_local_vs_exact"],
            "sd_S": d["summary"]["std_S_under_q"],
        })
    return rows


def load_benchmark():
    """n=30 paired benchmark rows, grouped into per-cell arm pairs."""
    rows = list(csv.DictReader((HERE / "results_csv" / "constrained_decoding_results.csv").open()))
    cells = defaultdict(dict)
    for r in rows:
        key = (r["prompt_id"], int(r["seed"]), int(r["target_len"]))
        cells[key][r["arm"]] = r
    return rows, cells


def per_length(rows, field):
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        out[int(r["target_len"])][r["arm"]].append(float(r[field]))
    return out


def paired_deltas(cells, field, length):
    return [
        float(p[ARM_SMC][field]) - float(p[ARM_LOCAL][field])
        for k, p in cells.items()
        if k[2] == length and ARM_SMC in p and ARM_LOCAL in p
    ]


# --------------------------------------------------------------------------- #
# Figure 1
# --------------------------------------------------------------------------- #


def figure1(plt):
    mc = load_mc()
    t2 = load_exact_t2()

    Ts = np.array([r["T"] for r in mc], dtype=float)
    KL = np.array([r["kl_primary"] for r in mc], dtype=float)
    conv = np.array([bool(r["converged"]) for r in mc])

    # Fit the accumulation rate on the CONVERGED points only, through the
    # origin (KL(0) = 0 by definition): a = sum(T*KL)/sum(T^2).
    Tc, Kc = Ts[conv], KL[conv]
    rate = float((Tc * Kc).sum() / (Tc**2).sum())

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=300,
                             gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor(PAGE)

    # ---- Panel A: accumulation -------------------------------------------- #
    ax = axes[0]
    grid_T = np.linspace(0, 34, 200)
    ax.plot(grid_T, rate * grid_T, color=BASE, linewidth=1.6, linestyle="--",
            zorder=2, label=f"linear fit  {rate:.3f} nats/token")

    ax.plot(Tc, Kc, color=C_SMC, linewidth=2.0, marker="o", markersize=9,
            markeredgecolor=SURFACE, markeredgewidth=2.0, zorder=4,
            label="SMC estimator (converged)")

    # T=30 is a lower bound: the SMC log-Z estimator had not converged
    # (Jensen gap 0.80), and its finite-sample bias is downward.
    for r in mc:
        if r["converged"]:
            continue
        T, k = r["T"], r["kl_primary"]
        ax.errorbar([T], [k], yerr=[[0.0], [rate * T - k]], fmt="none",
                    ecolor=C_SMC, elinewidth=1.8, capsize=0, zorder=3)
        ax.annotate("", xy=(T, rate * T), xytext=(T, k),
                    arrowprops=dict(arrowstyle="-|>", color=C_SMC, lw=1.8),
                    zorder=5)
        ax.plot([T], [k], marker="o", markersize=9, color=SURFACE,
                markeredgecolor=C_SMC, markeredgewidth=2.2, zorder=6,
                label="not converged - lower bound")
        ax.annotate(f"$\\geq$ {k:.2f}", xy=(T, k), xytext=(-14, -20),
                    textcoords="offset points", ha="center", fontsize=9,
                    color=INK2)

    for T, k, c in zip(Ts, KL, conv):
        if c:
            ax.annotate(f"{k:.2f}", xy=(T, k), xytext=(0, 11),
                        textcoords="offset points", ha="center", fontsize=9,
                        color=INK2)

    ax.set_xlim(0, 34)
    ax.set_ylim(0, max(rate * 34, KL.max() * 1.15))
    style(ax, "A  Bias accumulates linearly with horizon",
          "sequence length T (tokens)",
          "KL($q_{local}\\;\\|\\;p_{exact}$)   nats", xticks=[0, 10, 20, 30])
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")

    # Lower-right quadrant: the fit line rises to the upper right, so this is
    # the only region of the panel guaranteed to be free of marks.
    rates = "\n".join(f"T={int(t)}:  {k / t:.3f}" for t, k in zip(Ts, KL))
    ax.annotate(f"per-token rate\n{rates}", xy=(0.62, 0.05),
                xycoords="axes fraction", fontsize=8.5, color=MUTED,
                linespacing=1.6)

    # ---- Panel B: exact T=2 anchor ---------------------------------------- #
    ax = axes[1]
    con = [r for r in t2 if not r["control"]]
    ctl = [r for r in t2 if r["control"]]
    con.sort(key=lambda r: -r["kl"])
    labels = [r["prompt"] for r in con] + [f"{ctl[0]['prompt']}\n(control)"]
    vals = [r["kl"] for r in con] + [ctl[0]["kl"] if ctl else 0.0]
    colors = [C_LOCAL] * len(con) + [MUTED]

    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, height=0.62, color=colors, edgecolor=SURFACE,
            linewidth=2.0, zorder=3)
    for yi, v in zip(y, vals):
        ax.annotate(f"{v:.6f}" if abs(v) < 1e-9 else f"{v:.4f}",
                    xy=(v, yi), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5, color=MUTED)
    ax.set_xlim(0, max(vals) * 1.32)
    style(ax, "B  Exact oracle, T=2, full 32k vocabulary (real ggml q4_0)",
          "KL   nats", "")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.yaxis.grid(False)

    fig.suptitle(
        "Figure 1   Bias of local constrained decoding against the exact "
        "constrained posterior",
        fontsize=12.5, color=INK, x=0.008, ha="left", y=1.02,
        fontweight="bold")
    fig.tight_layout()
    fig.text(0.008, -0.04,
             "A: estimated by SMC on the benchmark prompt; T=30 did not "
             "converge (Jensen gap 0.80) and its finite-sample bias is "
             "downward, so it is a LOWER BOUND.   B: exact, untruncated, "
             "computed on the real ggml q4_0 weights, so the quantisation "
             "term is zero. Control $=0.000000$ exactly - with no constraint "
             "$Z_t\\equiv1$, so $S\\equiv0$ and KL$\\,=0$ by the identity.\n"
             "Panel B uses different (short) prompts from panel A and is the "
             "method's ground-truth anchor, NOT the left end of panel A's "
             "curve; KL is strongly context-dependent (these four prompts "
             "alone span 0.006-0.227 nats).",
             fontsize=8.5, color=MUTED, ha="left", va="top", linespacing=1.5)
    save(fig, "figure1_ground_truth")
    plt.close(fig)
    return rate


# --------------------------------------------------------------------------- #
# Figure 2
# --------------------------------------------------------------------------- #


def figure2(plt):
    rows, cells = load_benchmark()
    lengths = sorted({int(r["target_len"]) for r in rows})
    by_len = per_length(rows, "min_log_surviving_mass")

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=300)
    fig.patch.set_facecolor(PAGE)

    # ---- Panel A: min log Z by arm ---------------------------------------- #
    ax = axes[0]
    for arm in (ARM_SMC, ARM_LOCAL):
        means, los, his = [], [], []
        for L in lengths:
            v = by_len[L][arm]
            m = float(np.mean(v))
            lo, hi = bootstrap_ci(v, n_boot=10000, seed=12345)
            means.append(m); los.append(m - lo); his.append(hi - m)
        ax.errorbar(lengths, means, yerr=[los, his], color=ARM_COLOR[arm],
                    linewidth=2.0, marker="o", markersize=9, capsize=4,
                    markeredgecolor=SURFACE, markeredgewidth=2.0, zorder=3,
                    label=arm)
        ax.annotate(f"{means[-1]:.2f}", xy=(lengths[-1], means[-1]),
                    xytext=(9, -3), textcoords="offset points", fontsize=9,
                    color=INK2)
    # Headroom on the right so the end-of-line value labels are not clipped.
    span = lengths[-1] - lengths[0]
    ax.set_xlim(lengths[0] - 0.08 * span, lengths[-1] + 0.20 * span)
    style(ax, "A  Deepest trap reached (min $\\log Z_t$)",
          "sequence length T (tokens)",
          "min $\\log Z_t$   nats   (higher is better)", xticks=lengths)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="lower left")

    # ---- Panel B: paired gap ---------------------------------------------- #
    ax = axes[1]
    gaps, los, his, ps = [], [], [], []
    for L in lengths:
        d = paired_deltas(cells, "min_log_surviving_mass", L)
        g = float(np.mean(d))
        lo, hi = paired_bootstrap_ci(d, n_boot=10000, seed=12345)
        _, p = wilcoxon_signed_rank(d)
        gaps.append(g); los.append(g - lo); his.append(hi - g); ps.append(p)

    ax.bar(lengths, gaps, width=5.0, color=C_SMC, edgecolor=SURFACE,
           linewidth=2.0, zorder=3)
    ax.errorbar(lengths, gaps, yerr=[los, his], fmt="none", ecolor=INK2,
                elinewidth=1.5, capsize=4, zorder=4)
    ax.axhline(0, color=BASE, linewidth=0.8, zorder=2)
    for L, g, hi, p in zip(lengths, gaps, his, ps):
        ax.annotate(f"+{g:.2f}\np={p:.1e}", xy=(L, g + hi),
                    xytext=(0, 7), textcoords="offset points", ha="center",
                    fontsize=9, color=INK2, linespacing=1.4)
    ax.set_ylim(0, max(g + h for g, h in zip(gaps, his)) * 1.28)
    style(ax, "B  Paired gap, SMC $-$ LocalFilter  (n=30, 95% CI)",
          "sequence length T (tokens)",
          "$\\Delta$ min $\\log Z_t$   nats", xticks=lengths)

    fig.suptitle(
        "Figure 2   The depth trap: local filtering descends into "
        "low-mass states, SMC does not",
        fontsize=12.5, color=INK, x=0.008, ha="left", y=1.02,
        fontweight="bold")
    fig.tight_layout()
    # Explanatory text lives below the axes, never over the marks.
    fig.text(0.008, -0.04,
             "LocalFilter digs progressively deeper as the horizon grows "
             "($-5.08\\rightarrow-8.02$) while SMC stays flat "
             "($-1.03\\rightarrow-1.52$).   Gaps are paired within "
             "(prompt, seed, length); 95% CI from a paired bootstrap, "
             "p from a Wilcoxon signed-rank test; 30/30 pairs nonzero at "
             "every length.",
             fontsize=8.5, color=MUTED, ha="left", va="top", linespacing=1.5)
    save(fig, "figure2_depth_trap")
    plt.close(fig)
    return list(zip(lengths, gaps, ps))


def main() -> int:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"matplotlib unavailable: {exc}", file=sys.stderr)
        return 2

    print("Figure 1 ...")
    rate = figure1(plt)
    print(f"  accumulation rate (converged points, through origin): "
          f"{rate:.4f} nats/token")
    print("Figure 2 ...")
    gaps = figure2(plt)
    for L, g, p in gaps:
        print(f"  T={L}: paired gap {g:+.4f} nats, Wilcoxon p={p:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
