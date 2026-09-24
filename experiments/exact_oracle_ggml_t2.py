#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exact_oracle_ggml_t2.py
=======================

The T=2 untruncated oracle, computed on the REAL ggml q4_0 model.

Run under llamppl_env. This eliminates R1 (quantisation mismatch) by
construction rather than bounding it: the oracle runs on exactly the weights the
benchmark arms run on, so the quantisation term is zero, not 0.034 nats.

Why this is cheap
-----------------
S(x) = sum_t log Z_t(x_<t) depends only on x_1..x_{T-1}, and marginalising x_T
out of q gives exactly 1. At T=2 that leaves

    S(x_1)   = log Z_1 + log Z_2(x_1)
    q(x_1)   = p(x_1 | prompt) * 1[legal] / Z_1
    KL       = log E_q[e^S] - E_q[S]

so the whole computation is one forward pass at the prompt plus one per legal
first token -- about 22.8k passes, ~3.5 minutes at the measured 110 evals/s.

The KL math is imported from exact_oracle_mps rather than restated; that module
imports torch only lazily inside functions, so it loads fine here.

Bounding the flat-cache penalty
-------------------------------
Every particle in llamppl shares one flat KV cache and attends over ALL resident
tokens (feasibility report section 3). Evaluating 22.8k first tokens into one
trie would push K to ~22.8k, where attention costs 180,224*K = 4.1 GFLOP/token
against 2.39 GFLOP of matmul -- a ~2.7x slowdown, plus O(K^2) mask marshalling.
We therefore reset the context every --reset-every tokens, which keeps K small
and the attention overhead negligible. The resets cost ~0.5 s each.

Run
---
  ./llamppl_env/bin/python experiments/exact_oracle_ggml_t2.py \
      --prompt "The cat sat" --chart-none
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from constraint import can_follow, state_key  # noqa: E402
from exact_oracle_mps import analyse_marginalized, advance_tail  # noqa: E402

import llamppl as llp  # noqa: E402
from llamppl import llama_cpp  # noqa: E402

DEFAULT_MODEL = str(Path(__file__).resolve().parent.parent / "models" / "tinyllama-1.1b-chat-q4_0.bin")


def log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max()
    return x - (np.log(np.exp(x - m).sum()) + m)


def logsumexp_at(lp: np.ndarray, idx: np.ndarray) -> float:
    if idx.size == 0:
        return -np.inf
    v = lp[idx]
    m = v.max()
    return float(np.log(np.exp(v - m).sum()) + m)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="T=2 untruncated exact oracle on the real ggml q4_0 model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model-path", default=DEFAULT_MODEL)
    p.add_argument("--prompt", default="The cat sat")
    p.add_argument("--no-constraint", action="store_true",
                   help="Control: full vocabulary, no constraint. Must give "
                        "KL exactly 0 (Z_t == 1 so S == 0).")
    p.add_argument("--n-ctx", type=int, default=4096)
    p.add_argument("--reset-every", type=int, default=1024,
                   help="Reset the shared KV cache this often, to bound the "
                        "flat-cache attention penalty (see module docstring).")
    p.add_argument("--progress-every", type=int, default=2000)
    p.add_argument("--output-dir",
                   default=str(Path(__file__).resolve().parent / "results_json"))
    p.add_argument("--tag", default=None)
    args = p.parse_args(argv)

    tag = args.tag or (
        f"ggml_t2_{args.prompt.replace(' ', '_')}"
        f"{'_control' if args.no_constraint else '_constrained'}"
    )

    llp.LLaMAConfig.set_model_path(args.model_path)
    llp.LLaMAConfig.set_n_ctx(args.n_ctx)

    t_start = time.perf_counter()
    llama = llp.ActiveLLaMA()
    try:
        vocab_strs = [str(t) for t in llama.vocab]
        n_vocab = len(vocab_strs)

        # ---- legality at the root (tail is "", exactly as ConstraintModel starts)
        if args.no_constraint:
            legal_root = np.arange(n_vocab, dtype=np.int64)
        else:
            legal_root = np.array(
                [i for i in range(n_vocab) if can_follow("", vocab_strs[i])],
                dtype=np.int64,
            )

        # masks for the second step, keyed by state_key -- a handful of entries
        mask_cache: dict[int, np.ndarray] = {}

        def legal_for(tail: str) -> np.ndarray:
            if args.no_constraint:
                return np.arange(n_vocab, dtype=np.int64)
            k = state_key(tail)
            m = mask_cache.get(k)
            if m is None:
                m = np.array(
                    [i for i in range(n_vocab) if can_follow(tail, vocab_strs[i])],
                    dtype=np.int64,
                )
                mask_cache[k] = m
            return m

        def fresh_prompt_ctx():
            ctx = llp.LLaMAContext(llama)
            ctx.prompt(args.prompt)
            return ctx

        ctx = fresh_prompt_ctx()
        base_lp = log_softmax(np.asarray(ctx.logits(), dtype=np.float64))
        log_Z1 = logsumexp_at(base_lp, legal_root)
        log_q = base_lp[legal_root] - log_Z1

        print(f"prompt          : {args.prompt!r}")
        print(f"mode            : {'CONTROL' if args.no_constraint else 'constrained'}")
        print(f"vocabulary      : {n_vocab} (FULL -- no truncation)")
        print(f"legal x1        : {legal_root.size:,}")
        print(f"log Z1          : {log_Z1:.6f}")
        print(f"forward passes  : {legal_root.size + 1:,}")
        print()

        log_Z2 = np.empty(legal_root.size, dtype=np.float64)
        t0 = time.perf_counter()
        since_reset = 0

        for n, x1 in enumerate(legal_root):
            if since_reset >= args.reset_every:
                llama.reset()
                ctx = fresh_prompt_ctx()
                since_reset = 0
            c = llp.LLaMAContext(llama, ctx.trie, ctx.current_index,
                                 ctx.current_mask.copy(), ctx.kv_index)
            c.observe_token(int(x1))
            lp2 = log_softmax(np.asarray(c.logits(), dtype=np.float64))
            tail2 = advance_tail("", vocab_strs[int(x1)])
            log_Z2[n] = logsumexp_at(lp2, legal_for(tail2))
            since_reset += 1

            if args.progress_every and (n + 1) % args.progress_every == 0:
                el = time.perf_counter() - t0
                rate = (n + 1) / el
                eta = (legal_root.size - n - 1) / rate
                print(f"  {n + 1:>6,}/{legal_root.size:,}  "
                      f"{rate:5.1f} eval/s  eta {eta / 60:4.1f} min", flush=True)

        wall = time.perf_counter() - t0
    finally:
        try:
            llama_cpp.llama_free(llama.ctx)
        except Exception:
            pass

    ok = np.isfinite(log_Z2)
    leaked = float(np.sum(np.exp(log_q[~ok]))) if (~ok).any() else 0.0
    S_full = (log_Z1 + log_Z2)[ok]
    summary = analyse_marginalized(log_q[ok], S_full, leaked, strict=True)

    print()
    print("=" * 78)
    print("EXACT ORACLE (REAL GGML q4_0)  --  T=2, full vocabulary")
    print("=" * 78)
    print(f"  prompt                 : {args.prompt!r}")
    print(f"  mode                   : "
          f"{'CONTROL (no constraint)' if args.no_constraint else 'constrained'}")
    print(f"  legal x1               : {summary['n_prefixes']:,}")
    print(f"  KL(q_local || p_exact) : {summary['kl_local_vs_exact']:.6f} nats")
    print(f"  E_q[S]                 : {summary['mean_S_under_q']:.6f} nats")
    print(f"  sd_q[S]                : {summary['std_S_under_q']:.6f} nats")
    print(f"  leaked mass            : {summary['leaked_mass']:.3e}")
    print(f"  sum q + leaked         : "
          f"{summary['checks']['sum_q_plus_leak']:.9f}")
    print(f"  KL >= 0                : {summary['checks']['kl_nonneg']}")
    print(f"  wall                   : {wall:.1f}s "
          f"({summary['n_prefixes'] / wall:.1f} eval/s)")
    print("  quantisation term      : ZERO -- this is the model the arms use")
    print("=" * 78)

    out = Path(args.output_dir)
    meta = {
        "summary": summary,
        "args": vars(args),
        "log_Z1": log_Z1,
        "backend": "ggml q4_0 (real)",
        "model_path": args.model_path,
        "wall_time_s": wall,
        "n_vocab": n_vocab,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    (out / f"exact_oracle_{tag}.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(
        out / f"exact_oracle_{tag}.npz",
        legal_x1=legal_root, log_q=log_q, log_Z2=log_Z2, log_Z1=log_Z1,
    )
    print(f"\nJSON -> {out / f'exact_oracle_{tag}.json'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
