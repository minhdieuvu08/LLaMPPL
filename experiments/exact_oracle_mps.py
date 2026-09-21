#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exact_oracle_mps.py
===================

DRAFT -- NOT YET EXECUTED. See the REVIEW block below before running.

Ground-truth calibration for the constrained-decoding study. Enumerates the
*entire* legal trellis under a restricted vocabulary and computes the exact
constrained posterior, so that the bias of local filtering can be reported in
absolute terms instead of as an arm-vs-arm delta.

    p_exact(x)  =  prod_t p(x_t | x_<t) / Z        over all legal x in V'^T
    q_local(x)  =  prod_t p(x_t | x_<t) / Z_t      the LocalFilter arm

Everything is computed on a standalone PyTorch/MPS path; `llamppl`'s shared
flat KV cache is deliberately NOT used (every trellis path is distinct, so the
TokenTrie shares nothing here while imposing an O(K) attention penalty and
O(K^2) Python mask marshalling -- see the feasibility report, section 5.4).


THE RESULT THAT MAKES THIS CHEAP
--------------------------------
LocalFilter is not a sampler we need to estimate by Monte Carlo -- it is an
explicit autoregressive distribution we can evaluate in closed form on the same
trellis. Writing S(x) = sum_t log Z_t for the log-mass the constraint destroys
along x, the two distributions differ by exactly that factor:

    p_unnorm(x) = q_local(x) * exp(S(x))
    Z           = sum_x p_unnorm(x) = E_q[exp(S)]

    KL(q_local || p_exact) = log E_q[exp S]  -  E_q[S]

which is the cumulant-generating-function gap of S: non-negative by Jensen, and
**exactly zero iff S is constant across sequences.** That is the study's thesis
stated as an identity -- local filtering is unbiased precisely when the
constraint destroys the same mass along every path, and its bias is the spread
of the log-Z it discards.

Consequences:
  * The headline bias number needs NO sampling and NO SMC run. It is exact.
  * The estimator log E_q[e^S] - E_q[S] is high-variance when estimated from
    samples, which is exactly why the enumeration is worth doing.
  * It gives a free correctness check: KL >= 0 must hold, with equality when
    the constraint is vacuous.


SELF-CHECKS (all run automatically; failures are fatal)
-------------------------------------------------------
  1. sum_x q_local(x) + leaked = 1        proves the enumeration is exhaustive
  2. log p_unnorm - log q_local == S       telescoping identity, per sequence
  3. KL(q_local || p_exact) >= 0           Jensen
  4. KL computed two ways agree            direct sum vs the CGF identity


OUTPUTS
-------
  exact_oracle_<tag>.npz     sequences, log p_unnorm, log q_local, S, p_exact
  exact_oracle_<tag>.json    scalar summary + provenance
  stdout report

RUN
---
  # cost estimate only -- loads nothing, runs nothing:
  python experiments/exact_oracle_mps.py --dry-run --branch 16 --depth 6

  # the real thing:
  python experiments/exact_oracle_mps.py --branch 16 --depth 6 --precision fp16
"""

# =========================================================================== #
#                        >>> REVIEW BEFORE RUNNING <<<                        #
#                                                                             #
# R1. PRECISION MISMATCH -- the one that can invalidate the headline number.   #
#     The arms run ggml `q4_0`. This script runs PyTorch. If the oracle is     #
#     fp16 and the arms are q4_0, then                                        #
#         KL(arm || oracle) = algorithmic bias + quantisation error           #
#     and the number is uninterpretable. `--precision q4_0_sim` applies        #
#     GGML-style blockwise 4-bit quantisation (32-element blocks, symmetric,   #
#     fp16 scale) to approximate it, but it is NOT bit-identical to ggml's     #
#     kernel. `--validate-against-ggml` cross-checks next-token logprobs on a  #
#     sample of prefixes and reports the divergence. DECISION NEEDED: is a     #
#     simulated q4_0 acceptable, or must the oracle run through ggml itself    #
#     (far slower, but exactly the model the arms use)?                        #
#                                                                             #
# R2. TOKENIZER STRING FIDELITY. `can_follow` operates on token *strings*.     #
#     llamppl reads them via llama_token_to_str; HF gives SentencePiece        #
#     pieces with U+2581 for space. We normalise '▁' -> ' ', but any      #
#     residual mismatch silently changes which tokens are legal and therefore  #
#     changes the target distribution. `--validate-vocab` diffs the two vocab  #
#     string lists and refuses to run above --vocab-mismatch-tol.              #
#                                                                             #
# R3. VOCABULARY RESTRICTION is a stated limitation, not a free choice. V' is  #
#     the top-B tokens of p(.|prompt). Both the oracle and every arm must      #
#     share it, and the paper must say so. B=16 of 32000 is severe.            #
#                                                                             #
# R4. LEAKED MASS. If a node has no legal child in V', its q_local mass is     #
#     lost and check (1) reports the deficit. Non-trivial leakage means B is   #
#     too small for the constraint. Reported, never silently renormalised.     #
#                                                                             #
# R5. COST. --dry-run prints the estimate. torch/transformers are NOT          #
#     currently installed in llamppl_env.                                      #
# =========================================================================== #

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

# The single shared definition of the constraint. Imported, never copied: if the
# oracle and the arms ever disagreed about legality, the oracle would be ground
# truth for a different problem and nothing downstream would reveal it.
# constraint.py depends on nothing, which is what lets this script run in
# oracle_env (PyTorch, no llamppl) while the arms run in llamppl_env (ggml).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from constraint import can_follow, state_key  # noqa: E402

TAIL_CHARS = 16  # enough to recover the trailing word; constraint caps words at 5


# --------------------------------------------------------------------------- #
# Cost model (mirrors section 5 of the feasibility report)
# --------------------------------------------------------------------------- #


def cost_estimate(branch: int, depth: int, prompt_len: int) -> dict:
    """Forward passes and token-forwards for a full enumeration.

    One forward pass per INTERNAL node yields logits for all children, so the
    pass count is sum_{t=0}^{T-1} B^t. Because this path has no KV reuse across
    levels, each pass re-processes (prompt_len + t) tokens -- that multiplier is
    the dominant cost and the reason to keep the prompt short.
    """
    nodes = [branch**t for t in range(depth)]  # internal nodes by level
    passes = sum(nodes)
    token_forwards = sum(n * (prompt_len + t) for t, n in enumerate(nodes))
    leaves = branch**depth
    # 2 * non-embedding params, TinyLlama-1.1B GQA
    gflop_per_token = 2.2
    return {
        "internal_nodes": passes,
        "leaves_upper_bound": leaves,
        "token_forwards": token_forwards,
        "pflop": token_forwards * gflop_per_token / 1e6,
        "hours_at_1_tflops": token_forwards * gflop_per_token / 1e3 / 3600,
        "hours_at_5_tflops": token_forwards * gflop_per_token / 5e3 / 3600,
        "hours_at_10_tflops": token_forwards * gflop_per_token / 1e4 / 3600,
    }


def print_cost(est: dict, branch: int, depth: int, prompt_len: int) -> None:
    print("=" * 78)
    print(f"COST ESTIMATE   B={branch}  T={depth}  prompt={prompt_len} tokens")
    print("=" * 78)
    print(f"  internal nodes (forward passes) : {est['internal_nodes']:,}")
    print(f"  leaves (upper bound)            : {est['leaves_upper_bound']:,}")
    print(f"  token-forwards                  : {est['token_forwards']:,}")
    print(f"  total compute                   : {est['pflop']:.2f} PFLOP")
    print(f"  wall @  1 TFLOP/s effective     : {est['hours_at_1_tflops']:.2f} h")
    print(f"  wall @  5 TFLOP/s effective     : {est['hours_at_5_tflops']:.2f} h")
    print(f"  wall @ 10 TFLOP/s effective     : {est['hours_at_10_tflops']:.2f} h")
    print()
    print("  Leaf counts are upper bounds: the constraint prunes, and nodes with")
    print("  no legal child in V' are dropped (their mass is reported as leaked).")
    print("  MPS throughput on this machine is UNMEASURED -- the three rates")
    print("  bracket it rather than predict it.")
    print("=" * 78)


# --------------------------------------------------------------------------- #
# Quantisation (R1)
# --------------------------------------------------------------------------- #


def quantize_q4_0_sim(weight, block: int = 32):
    """GGML-style q4_0: symmetric 4-bit, one fp16 scale per 32-element block.

    Simulated -- dequantised back to the compute dtype immediately, so this
    reproduces q4_0's *numerical error*, not its memory layout or its kernel.
    Rounding order inside ggml's SIMD path differs, so agreement with the real
    q4_0 is close but not exact. This is exactly what R1 asks you to sign off on.
    """
    import torch

    orig_shape = weight.shape
    flat = weight.reshape(-1).float()
    pad = (-flat.numel()) % block
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    blocks = flat.reshape(-1, block)

    # q4_0: values map to [-8, 7]; scale = absmax / -8 (ggml's convention)
    amax_idx = blocks.abs().argmax(dim=1, keepdim=True)
    amax = torch.gather(blocks, 1, amax_idx)
    scale = amax / -8.0
    inv = torch.where(scale != 0, 1.0 / scale, torch.zeros_like(scale))
    q = torch.clamp((blocks * inv + 8.5).floor(), 0, 15)
    deq = (q - 8.0) * scale

    out = deq.reshape(-1)[: flat.numel() - pad if pad else flat.numel()]
    return out.reshape(orig_shape).to(weight.dtype)


def apply_q4_0_sim(model) -> int:
    """Quantise every 2-D linear weight, as llama.cpp's q4_0 conversion does.

    Embeddings and the LM head are left alone: the converter keeps
    tok_embeddings/output in higher precision, which is consistent with the
    observed 789 MB file size.
    """
    import torch

    n = 0
    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear) and module.weight.dim() == 2:
                if "lm_head" in name:
                    continue
                module.weight.copy_(quantize_q4_0_sim(module.weight))
                n += 1
    return n


# --------------------------------------------------------------------------- #
# Vocabulary (R2, R3)
# --------------------------------------------------------------------------- #


def hf_token_strings(tokenizer, n_vocab: int) -> list[str]:
    """Token strings in the form `can_follow` expects.

    llamppl reads pieces through llama_token_to_str, which renders the
    SentencePiece space marker U+2581 as a literal space. HF's
    convert_ids_to_tokens keeps the marker, so we translate.

    Byte-fallback pieces need care. Llama reserves ids 3..258 for <0x00>..<0xFF>;
    HF returns the literal spelling "<0x41>" while ggml decodes it to "A". Since
    `can_follow` tests `s[0].isalpha()` and the stripped length, treating these
    as empty would make 52 tokens -- every ASCII letter -- silently legal
    everywhere, changing the target distribution. We therefore decode the byte
    exactly as llamppl does: `bytes([n]).decode('utf-8', errors='ignore')`, so
    bytes >= 0x80, which are not valid UTF-8 standalone, collapse to "" in both
    implementations.
    """
    import re

    byte_tok = re.compile(r"^<0[xX]([0-9a-fA-F]{2})>$")
    out = []
    for i in range(n_vocab):
        tok = tokenizer.convert_ids_to_tokens(i)
        if tok is None:
            out.append("")
            continue
        m = byte_tok.match(tok)
        if m:
            out.append(bytes([int(m.group(1), 16)]).decode("utf-8", errors="ignore"))
            continue
        if tok.startswith("<") and tok.endswith(">"):
            # Genuine control tokens (<unk>, <s>, </s>): ggml renders these as
            # empty after errors='ignore'.
            out.append("")
            continue
        out.append(tok.replace("▁", " "))
    return out


def validate_vocab(hf_strings: list[str], tol: float, ref_path: Path) -> dict:
    """Cross-check HF token strings against ggml's vocabulary (R2).

    Reads the ggml vocabulary from the reference dump rather than importing
    llamppl, which is not available in oracle_env. What matters is not raw
    string equality but whether *legality* differs: `can_follow` reads only the
    stripped length and the first character, so two spellings that agree on
    those are interchangeable for this study.
    """
    if not ref_path or not Path(ref_path).is_file():
        return {"ok": False,
                "reason": f"ggml reference dump not found at {ref_path}; "
                          "produce it first with --dump-ggml-logits under "
                          "llamppl_env"}
    ref = np.load(ref_path, allow_pickle=True)
    if "ggml_vocab" not in ref:
        return {"ok": False,
                "reason": "reference dump predates ggml_vocab; re-dump it"}
    ggml_strings = [str(x) for x in ref["ggml_vocab"]]

    n = min(len(ggml_strings), len(hf_strings))
    # Compare only where it can change legality: can_follow reads lengths and
    # the first character, so exact string equality is the strict test.
    mismatches = [i for i in range(n) if ggml_strings[i] != hf_strings[i]]
    # The decisive check is whether legality itself differs, for each automaton
    # state the constraint can occupy.
    legality_diffs = 0
    probe_states = ["", "a", "ab", "abc", "abcd", "abcde"]
    for i in mismatches:
        for s in probe_states:
            if can_follow(s, ggml_strings[i]) != can_follow(s, hf_strings[i]):
                legality_diffs += 1
                break
    frac = legality_diffs / n if n else 1.0
    return {
        "ok": frac <= tol,
        "n_compared": n,
        "n_string_mismatch": len(mismatches),
        "n_legality_mismatch": legality_diffs,
        "frac_legality_mismatch": frac,
        "tol": tol,
    }


def ggml_probe_prefixes(prompt: str) -> list[str]:
    """Prefixes at which to compare ggml against the torch simulation.

    Deliberately spans the states the enumeration will actually occupy: the bare
    prompt, and continuations of the short-word form the constraint forces. A
    check only at the prompt would miss drift that accumulates with depth.
    """
    return [
        prompt,
        prompt + " on",
        prompt + " on the",
        prompt + " on the mat",
        prompt + " and",
        prompt + " up",
        prompt + " down and",
        prompt + " by the door",
    ]


def dump_ggml_logprobs(prefixes: list[str], out_path: Path) -> dict:
    """Run under llamppl_env: next-token logprobs from the real ggml q4_0 model.

    Written to disk so the torch side (a separate venv, since torch must not
    perturb the environment the benchmark numbers came from) can compare against
    it. Token IDs are stored alongside the logprobs and the comparison is driven
    by those IDs, so this check isolates *quantisation* error -- tokenizer
    disagreement is R2's job, measured separately.
    """
    import llamppl as llp
    from llamppl import llama_cpp

    model_path = str(Path.home() / "Projects/llamppl/models/tinyllama-1.1b-chat-q4_0.bin")
    llp.LLaMAConfig.set_model_path(model_path)
    llp.LLaMAConfig.set_n_ctx(512)

    active = llp.ActiveLLaMA()
    try:
        # The ggml vocabulary travels with the logprobs: R2 needs it too, and
        # llamppl is equally unimportable from oracle_env. One dump serves both
        # checks and guarantees they describe the same ggml build.
        ggml_vocab = [str(t) for t in active.vocab]
        records = []
        for text in prefixes:
            ctx = llp.LLaMAContext(active)
            ctx.prompt(text)
            logits = np.asarray(ctx.logits(), dtype=np.float64)
            m = logits.max()
            logp = logits - (np.log(np.exp(logits - m).sum()) + m)
            ids = [t.token_id for t in active.tokenize(text)]
            records.append({"text": text, "ids": ids, "logp": logp})
    finally:
        try:
            llama_cpp.llama_free(active.ctx)
        except Exception:
            pass

    np.savez_compressed(
        out_path,
        texts=np.array([r["text"] for r in records], dtype=object),
        ids=np.array([np.array(r["ids"], dtype=np.int32) for r in records],
                     dtype=object),
        logp=np.stack([r["logp"] for r in records]),
        ggml_vocab=np.array(ggml_vocab, dtype=object),
    )
    return {"n_prefixes": len(records), "n_vocab": len(ggml_vocab),
            "path": str(out_path)}


def compare_against_ggml(model, ref_path: Path, device, tol: float) -> dict:
    """Quantify R1: how far is PyTorch q4_0_sim from the ggml q4_0 the arms use?

    The reported number that matters is the KL between the two next-token
    distributions. Any such divergence enters KL(arm || oracle) additively, so
    it bounds how much of the final result could be quantisation artefact rather
    than algorithmic bias.
    """
    import torch

    ref = np.load(ref_path, allow_pickle=True)
    texts, ids_arr, ref_logp = ref["texts"], ref["ids"], ref["logp"]
    bos = int(getattr(model.config, "bos_token_id", 1) or 1)

    rows = []
    for i, text in enumerate(texts):
        ids = [bos] + [int(x) for x in ids_arr[i]]
        t = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(t).logits[0, -1, :].float().cpu().numpy().astype(np.float64)
        m = logits.max()
        mine = logits - (np.log(np.exp(logits - m).sum()) + m)
        theirs = ref_logp[i][: mine.size]

        p_ref = np.exp(theirs)
        kl = float(np.sum(p_ref * (theirs - mine)))
        rows.append({
            "text": str(text),
            "kl_ggml_to_sim": kl,
            "max_abs_dlogp": float(np.max(np.abs(mine - theirs))),
            "top1_agree": bool(int(np.argmax(mine)) == int(np.argmax(theirs))),
            # Where it actually bites: the top of the distribution, which is
            # where V' will be drawn from.
            "top16_overlap": len(
                set(np.argsort(-mine)[:16].tolist())
                & set(np.argsort(-theirs)[:16].tolist())
            ),
        })

    kls = [r["kl_ggml_to_sim"] for r in rows]
    agg = {
        "n_prefixes": len(rows),
        "mean_kl": float(np.mean(kls)),
        "max_kl": float(np.max(kls)),
        "top1_agree_frac": float(np.mean([r["top1_agree"] for r in rows])),
        "mean_top16_overlap": float(np.mean([r["top16_overlap"] for r in rows])),
        "tol": tol,
        "ok": bool(np.max(kls) <= tol),
        "rows": rows,
    }
    return agg


def build_restricted_vocab(prompt_logits, vocab_strings, branch: int,
                           apply_constraint: bool = True) -> list[int]:
    """V' = the `branch` most probable tokens at the prompt (R3).

    Deterministic, prompt-dependent, trivially reproducible, and identical for
    the oracle and every arm. Tokens that are illegal in every automaton state
    are skipped -- they would only waste enumeration width.
    """
    order = np.argsort(-prompt_logits)
    probe_states = ["", "a", "ab", "abc", "abcd", "abcde"]
    chosen = []
    for idx in order:
        s = vocab_strings[idx]
        # In the control there is no constraint, so V' must be the plain top-B:
        # pre-filtering would change the support and break comparability.
        if (not apply_constraint) or any(can_follow(st, s) for st in probe_states):
            chosen.append(int(idx))
        if len(chosen) >= branch:
            break
    return chosen


def build_restricted_vocab_plain(prompt_logits, branch: int) -> list[int]:
    """V' = the plain top-B tokens, with NO legality pre-filter.

    The filtered variant above removes every token the constraint could ever
    reject, which leaves a V' the constraint cannot act on -- it silently
    turns the run into the --no-constraint control. Default to plain so the
    constraint can actually prune, and so leaked mass (R4) is meaningful.
    """
    return [int(i) for i in np.argsort(-prompt_logits)[:branch]]


# --------------------------------------------------------------------------- #
# Enumeration
# --------------------------------------------------------------------------- #


class MaskCacheVprime:
    """Legality of each token in V', keyed by state_key -- ~7 distinct entries.

    With `constraint_on=False` every token in V' is legal, which turns the run
    into the CONTROL described in --no-constraint: it isolates how much of the
    measured KL is caused by restricting to V' at all, rather than by the
    word-length constraint under study.
    """

    def __init__(self, vprime_strings: list[str], constraint_on: bool = True):
        self.vprime_strings = vprime_strings
        self.constraint_on = constraint_on
        self._cache: dict[int, np.ndarray] = {}

    def get(self, tail: str) -> np.ndarray:
        if not self.constraint_on:
            return np.ones(len(self.vprime_strings), dtype=bool)
        key = state_key(tail)
        m = self._cache.get(key)
        if m is None:
            m = np.array(
                [can_follow(tail, s) for s in self.vprime_strings], dtype=bool
            )
            self._cache[key] = m
        return m


def advance_tail(tail: str, token_str: str) -> str:
    """Trailing context after appending a token.

    `can_follow` reads only `len(str_so_far) == 0` and `str_so_far.split()[-1]`,
    both of which are determined by the last few characters -- but only if we
    keep whatever whitespace terminates the current word. Truncating to the last
    TAIL_CHARS characters preserves that (words are capped at 5 by the
    constraint), while keeping per-node state to a fixed-width string.
    """
    return (tail + token_str)[-TAIL_CHARS:]


def constraint_activity(vprime_strings: list[str]) -> dict:
    """Does the constraint actually bite on this V'?

    A V' of purely non-alphabetic-initial tokens is unconditionally legal --
    can_follow short-circuits on `not s[0].isalpha()` -- so the enumeration
    would silently measure V'-truncation bias and nothing about the constraint.
    That exact configuration produced a 12-minute run whose headline number was
    about the wrong thing, so it is now checked BEFORE enumerating.
    """
    probe_states = ["", "a", "ab", "abc", "abcd", "abcde"]
    pairs = [(st, t) for st in probe_states for t in vprime_strings]
    rejected = [(st, t) for st, t in pairs if not can_follow(st, t)]
    alpha_initial = [t for t in vprime_strings if t and t[0].isalpha()]
    return {
        "n_pairs": len(pairs),
        "n_rejected": len(rejected),
        "reject_fraction": len(rejected) / len(pairs) if pairs else 0.0,
        "n_alpha_initial": len(alpha_initial),
        "active": len(rejected) > 0,
    }


def enumerate_trellis(model, tokenizer, args, vprime, vprime_strings, device):
    """Breadth-first exact enumeration. Returns per-leaf arrays.

    Level t holds M_t live prefixes. One batched forward per chunk gives the
    next-token distribution for each; children are the legal members of V'.
    Running totals carried per node:
        log_p  = sum_t log p(x_t | x_<t)   full-vocabulary softmax
        log_S  = sum_t log Z_t             mass the constraint destroyed
    """
    import torch

    prompt_ids = tokenizer(args.prompt, return_tensors="pt").input_ids[0].tolist()
    masks = MaskCacheVprime(vprime_strings, constraint_on=not args.no_constraint)
    vprime_t = torch.tensor(vprime, dtype=torch.long, device=device)

    # Live frontier
    seqs = [[]]                      # bridge tokens only
    tails = [""]
    log_p = np.zeros(1, dtype=np.float64)
    log_S = np.zeros(1, dtype=np.float64)

    leaked_mass = 0.0                # q_local mass lost to nodes with no child
    stats = {"levels": []}

    n_levels = (args.depth - 1) if getattr(args, 'kl_only', False) else args.depth
    for depth in range(n_levels):
        t0 = time.perf_counter()
        n_nodes = len(seqs)
        child_seqs, child_tails = [], []
        child_lp, child_lS = [], []

        for start in range(0, n_nodes, args.chunk):
            stop = min(start + args.chunk, n_nodes)
            batch = [prompt_ids + s for s in seqs[start:stop]]
            ids = torch.tensor(batch, dtype=torch.long, device=device)
            with torch.no_grad():
                out = model(ids)
            # Full-vocabulary log-softmax: log p(. | prefix) unrestricted, which
            # is what p_unnorm must accumulate. Restricting first would change
            # the target distribution.
            lp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
            lp_v = lp.index_select(1, vprime_t).cpu().numpy().astype(np.float64)

            for r, node in enumerate(range(start, stop)):
                tail = tails[node]
                legal = masks.get(tail)
                if not legal.any():
                    # Dead end inside V': this node's q_local mass is lost.
                    leaked_mass += math.exp(log_p[node] - log_S[node])
                    continue
                row = lp_v[r]
                legal_lp = row[legal]
                logZ = float(
                    np.log(np.exp(legal_lp - legal_lp.max()).sum()) + legal_lp.max()
                )
                idxs = np.flatnonzero(legal)
                for j, tok_pos in enumerate(idxs):
                    child_seqs.append(seqs[node] + [vprime[tok_pos]])
                    child_tails.append(
                        advance_tail(tail, vprime_strings[tok_pos])
                    )
                    child_lp.append(log_p[node] + float(legal_lp[j]))
                    child_lS.append(log_S[node] + logZ)

        seqs, tails = child_seqs, child_tails
        log_p = np.array(child_lp, dtype=np.float64)
        log_S = np.array(child_lS, dtype=np.float64)
        dt = time.perf_counter() - t0
        stats["levels"].append(
            {"depth": depth + 1, "parents": n_nodes, "children": len(seqs),
             "seconds": dt}
        )
        print(f"  level {depth + 1}/{n_levels}: {n_nodes:,} -> {len(seqs):,} "
              f"nodes  ({dt:.1f}s)")
        if not seqs:
            break

    if getattr(args, "kl_only", False):
        return {
            "frontier": (seqs, tails, log_p, log_S),
            "masks": masks,
            "prompt_ids": prompt_ids,
            "leaked_mass": leaked_mass,
            "stats": stats,
        }

    return {
        "sequences": np.array(seqs, dtype=np.int32) if seqs else np.zeros((0, 0), np.int32),
        "log_p_unnorm": log_p,
        "log_S": log_S,
        "log_q_local": log_p - log_S,
        "leaked_mass": leaked_mass,
        "stats": stats,
    }


def finalize_marginalized(model, args, frontier, vprime, vprime_strings,
                          masks, device, prompt_ids):
    """Add log Z_T to each depth-(T-1) node and return the KL inputs.

    S(x) = sum_{t=1..T} log Z_t(x_<t) depends only on x_1..x_{T-1}, and
    marginalising x_T out of q gives exactly 1 (the legal continuations
    renormalise to unity). So

        KL = log E_{q(x_1..x_{T-1})}[e^S] - E_{q(x_1..x_{T-1})}[S]

    needs no leaves at all. Expanding them costs a factor of B in both time and
    memory and contributes nothing to the KL -- the depth-6 B=16 run spent 684 of
    its 721 seconds materialising 16.7M leaves this identity does not use.

    Leaves are still required for p_exact and total variation, so the full
    enumeration path is kept for those; this is the KL-only fast path.
    """
    import torch

    seqs, tails, log_p, log_S = frontier
    vprime_t = torch.tensor(vprime, dtype=torch.long, device=device)
    n = len(seqs)
    logZ_T = np.empty(n, dtype=np.float64)

    for start in range(0, n, args.chunk):
        stop = min(start + args.chunk, n)
        batch = [prompt_ids + s for s in seqs[start:stop]]
        ids = torch.tensor(batch, dtype=torch.long, device=device)
        with torch.no_grad():
            out = model(ids)
        lp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
        lp_v = lp.index_select(1, vprime_t).cpu().numpy().astype(np.float64)
        for r, node in enumerate(range(start, stop)):
            legal = masks.get(tails[node])
            if not legal.any():
                logZ_T[node] = -np.inf
                continue
            ll = lp_v[r][legal]
            m = ll.max()
            logZ_T[node] = float(np.log(np.exp(ll - m).sum()) + m)

    ok = np.isfinite(logZ_T)
    log_q_prefix = (log_p - log_S)[ok]
    S_full = (log_S + logZ_T)[ok]
    leaked = float(np.sum(np.exp((log_p - log_S)[~ok]))) if (~ok).any() else 0.0
    return log_q_prefix, S_full, leaked


def analyse_marginalized(log_q_prefix, S_full, leaked, strict: bool) -> dict:
    """KL via the marginalised identity. Same number, no leaves."""
    if log_q_prefix.size == 0:
        return {"extinct": True, "extinction_depth": None, "n_sequences": 0,
                "leaked_mass": leaked, "kl_local_vs_exact": float("nan"),
                "level_stats": [], "checks": {},
                "problems": ["extinct before the target depth"]}

    def lse(a):
        m = a.max()
        return float(np.log(np.exp(a - m).sum()) + m)

    q = np.exp(log_q_prefix)
    mean_S = float(np.sum(q * S_full))
    kl = lse(log_q_prefix + S_full) - mean_S
    std_S = float(np.sqrt(max(0.0, np.sum(q * (S_full - mean_S) ** 2))))

    checks = {
        "sum_q_plus_leak": float(q.sum() + leaked),
        "kl_nonneg": bool(kl >= -1e-9),
    }
    problems = []
    if abs(checks["sum_q_plus_leak"] - 1.0) > 1e-6:
        problems.append(
            f"prefix q mass is {checks['sum_q_plus_leak']:.9f}, expected 1.0")
    if not checks["kl_nonneg"]:
        problems.append("KL < 0")
    if problems and strict:
        raise SystemExit("SELF-CHECK FAILED:\n  " + "\n  ".join(problems))

    return {
        "n_prefixes": int(log_q_prefix.size),
        "n_sequences": int(log_q_prefix.size),
        "kl_local_vs_exact": kl,
        "kl_identity": kl,
        "mean_S_under_q": mean_S,
        "std_S_under_q": std_S,
        "leaked_mass": leaked,
        "reverse_kl": float("nan"),      # needs leaves
        "total_variation": float("nan"),  # needs leaves
        "log_Z": float("nan"),
        "marginalized": True,
        "checks": checks,
        "problems": problems,
    }


# --------------------------------------------------------------------------- #
# Analysis + self-checks
# --------------------------------------------------------------------------- #


def analyse(res: dict, strict: bool) -> dict:
    lp, lS, lq = res["log_p_unnorm"], res["log_S"], res["log_q_local"]
    if lp.size == 0:
        # Total extinction: every path hit a state with no legal continuation.
        # This is a RESULT, not an error -- it is the cornering regime the
        # word-length constraint fails to produce on space-prefixed vocabularies
        # -- so it is reported with its leaked mass and extinction depth rather
        # than aborting. KL is undefined because q_local has no support.
        levels = res["stats"]["levels"]
        died = next((L["depth"] for L in levels if L["children"] == 0), None)
        return {
            "extinct": True,
            "extinction_depth": died,
            "n_sequences": 0,
            "leaked_mass": res["leaked_mass"],
            "kl_local_vs_exact": float("nan"),
            "level_stats": levels,
            "checks": {},
            "problems": ["extinct: no path reached the target depth"],
        }

    def lse(a):
        m = a.max()
        return float(np.log(np.exp(a - m).sum()) + m)

    log_Z = lse(lp)
    log_p_exact = lp - log_Z
    q = np.exp(lq)
    p = np.exp(log_p_exact)

    kl_direct = float(np.sum(q * (lq - log_p_exact)))
    mean_S = float(np.sum(q * lS))
    # The identity: KL = log E_q[e^S] - E_q[S]
    kl_identity = lse(lq + lS) - mean_S
    rev_kl = float(np.sum(p * (log_p_exact - lq)))
    tv = float(0.5 * np.abs(p - q).sum())
    # Two-pass variance. The one-pass form E[S^2] - E[S]^2 cancels
    # catastrophically exactly when S is near-constant -- which is the regime
    # the KL identity is about, so it would be wrong precisely where it matters.
    std_S = float(np.sqrt(max(0.0, np.sum(q * (lS - mean_S) ** 2))))

    checks = {
        "sum_q_plus_leak": float(q.sum() + res["leaked_mass"]),
        "telescoping_max_abs_err": float(np.max(np.abs((lp - lS) - lq))),
        "kl_nonneg": bool(kl_direct >= -1e-9),
        "kl_two_ways_agree": float(abs(kl_direct - kl_identity)),
    }
    problems = []
    if abs(checks["sum_q_plus_leak"] - 1.0) > 1e-6:
        problems.append(
            f"q_local mass is {checks['sum_q_plus_leak']:.9f}, expected 1.0 -- "
            "the enumeration is not exhaustive"
        )
    if checks["telescoping_max_abs_err"] > 1e-9:
        problems.append("telescoping identity violated")
    if not checks["kl_nonneg"]:
        problems.append("KL < 0")
    if checks["kl_two_ways_agree"] > 1e-6:
        problems.append("the two KL computations disagree")
    if problems and strict:
        raise SystemExit("SELF-CHECK FAILED:\n  " + "\n  ".join(problems))

    return {
        "n_sequences": int(lp.size),
        "log_Z": log_Z,
        "kl_local_vs_exact": kl_direct,
        "kl_identity": kl_identity,
        "reverse_kl": rev_kl,
        "total_variation": tv,
        "mean_S_under_q": mean_S,
        "std_S_under_q": std_S,
        "leaked_mass": res["leaked_mass"],
        "checks": checks,
        "problems": problems,
    }


def print_report(summary: dict, args) -> None:
    print()
    print("=" * 78)
    print("EXACT ORACLE  --  LocalFilter vs the true constrained posterior")
    print("=" * 78)
    mode = "CONTROL (V' only, no constraint)" if args.no_constraint else "constrained"
    print(f"  B={args.branch}  T={args.depth}  precision={args.precision}  mode={mode}")
    if summary.get("extinct"):
        print()
        print(f"  EXTINCT at depth {summary['extinction_depth']} of {args.depth}")
        print(f"  leaked q mass           : {summary['leaked_mass']:.6f}")
        print("  Every path reached a state with no legal continuation in V'.")
        print("  KL is undefined: q_local has no support at the target depth.")
        print("  This is the cornering regime -- the constraint genuinely traps")
        print("  the model here, which it does not on space-prefixed vocabularies.")
        for L in summary["level_stats"]:
            print(f"    level {L['depth']}: {L['parents']:,} -> {L['children']:,}")
        print("=" * 78)
        return
    print(f"  complete legal sequences : {summary['n_sequences']:,}")
    print(f"  leaked q mass (no child) : {summary['leaked_mass']:.3e}")
    print()
    print(f"  KL(q_local || p_exact)   : {summary['kl_local_vs_exact']:.6f} nats")
    if np.isfinite(summary.get("reverse_kl", float("nan"))):
        print(f"  reverse KL               : {summary['reverse_kl']:.6f} nats")
        print(f"  total variation          : {summary['total_variation']:.6f}")
    else:
        print("  reverse KL / TV          : n/a (--kl-only skips the leaves)")
    print()
    print(f"  E_q[S]                   : {summary['mean_S_under_q']:.6f} nats")
    print(f"  sd_q[S]                  : {summary['std_S_under_q']:.6f} nats")
    print("  (KL = log E_q[e^S] - E_q[S]; it is zero iff S is constant, so")
    print("   sd_q[S] is the mechanism behind the bias.)")
    print()
    c = summary["checks"]
    print("  self-checks")
    print(f"    sum q + leaked = 1     : {c['sum_q_plus_leak']:.9f}")
    if "telescoping_max_abs_err" in c:
        print(f"    telescoping max err    : {c['telescoping_max_abs_err']:.2e}")
    print(f"    KL >= 0                : {c['kl_nonneg']}")
    if "kl_two_ways_agree" in c:
        print(f"    KL two ways agree      : {c['kl_two_ways_agree']:.2e}")
    if summary["problems"]:
        print("  PROBLEMS:")
        for p in summary["problems"]:
            print(f"    - {p}")
    print("=" * 78)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exact constrained posterior via full trellis enumeration.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model-dir",
                   default=str(Path.home() / "Projects/llamppl/models/TinyLlama-1.1B-Chat-v1.0"))
    p.add_argument("--prompt", default="The cat sat",
                   help="Kept SHORT on purpose: with no KV reuse across levels, "
                        "every forward pass re-processes the prompt, so its "
                        "length multiplies the whole enumeration cost.")
    p.add_argument("--branch", type=int, default=16, help="|V'|")
    p.add_argument("--depth", type=int, default=6, help="sequence length T")
    p.add_argument("--precision", choices=["fp32", "fp16", "q4_0_sim"],
                   default="fp16",
                   help="q4_0_sim approximates the arms' quantisation -- see R1.")
    p.add_argument("--device", default="mps", choices=["mps", "cpu"])
    p.add_argument("--chunk", type=int, default=512, help="batch size per forward")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the cost estimate and exit. Loads nothing.")
    p.add_argument("--validate-vocab", action="store_true", default=True,
                   help="Cross-check HF token strings against ggml's (R2).")
    p.add_argument("--no-validate-vocab", dest="validate_vocab",
                   action="store_false")
    p.add_argument("--vocab-mismatch-tol", type=float, default=0.001,
                   help="Max fraction of the vocabulary whose LEGALITY may "
                        "differ between the two tokenizers before we refuse.")
    p.add_argument("--kl-only", action="store_true",
                   help="Use the marginalised identity: S depends only on the "
                        "first T-1 tokens, so the leaves are never needed for "
                        "KL. Saves a factor of B in time and memory. Forgoes "
                        "p_exact-dependent quantities (reverse KL, TV).")
    p.add_argument("--full-vocab", action="store_true",
                   help="V' = the entire vocabulary: NO truncation. Only "
                        "tractable with --kl-only at T=2 (|V| forward passes), "
                        "but it is the one untruncated ground-truth number.")
    p.add_argument("--vprime-mode", choices=["plain", "legal-filtered"],
                   default="plain",
                   help="plain = top-B, constraint free to prune (default). "
                        "legal-filtered = drop tokens illegal in every state, "
                        "which can render the constraint vacuous.")
    p.add_argument("--allow-inactive-constraint", action="store_true",
                   help="Proceed even if the constraint rejects nothing on V'.")
    p.add_argument("--no-constraint", action="store_true",
                   help="CONTROL run: disable the word-length constraint so the "
                        "only restriction left is V' itself. Isolates how much "
                        "of the measured KL is an artefact of top-B truncation "
                        "rather than of the constraint under study.")
    p.add_argument("--dump-ggml-logits", default=None, metavar="PATH",
                   help="Run under llamppl_env: write real ggml q4_0 next-token "
                        "logprobs to PATH, then exit. Needs no torch.")
    p.add_argument("--validate-against-ggml", default=None, metavar="PATH",
                   help="Compare q4_0_sim against the ggml dump at PATH (R1).")
    p.add_argument("--ggml-ref", default=None, metavar="PATH",
                   help="ggml reference dump used for the R2 vocabulary check "
                        "when --validate-against-ggml is not also requested.")
    p.add_argument("--ggml-kl-tol", type=float, default=0.05,
                   help="Max KL (nats) between ggml q4_0 and q4_0_sim next-token "
                        "distributions before we refuse. This divergence enters "
                        "the final KL additively, so it bounds how much of the "
                        "result could be quantisation artefact.")
    p.add_argument("--strict", action="store_true", default=True,
                   help="Abort on any failed self-check.")
    p.add_argument("--no-strict", dest="strict", action="store_false")
    p.add_argument("--tag", default=None, help="Output filename tag.")
    p.add_argument("--output-dir",
                   default=str(Path(__file__).resolve().parent / "results_json"))
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    tag = args.tag or f"B{args.branch}_T{args.depth}_{args.precision}"

    # This mode runs in llamppl_env and must not touch torch.
    if args.dump_ggml_logits:
        prefixes = ggml_probe_prefixes(args.prompt)
        info = dump_ggml_logprobs(prefixes, Path(args.dump_ggml_logits))
        print(f"wrote {info['n_prefixes']} ggml reference prefixes -> {info['path']}")
        return 0

    # Prompt length needs the tokenizer; for --dry-run approximate it so the
    # estimate stays dependency-free.
    approx_prompt_len = max(1, len(args.prompt.split()) + 1)
    est = cost_estimate(args.branch, args.depth, approx_prompt_len)
    print_cost(est, args.branch, args.depth, approx_prompt_len)
    if args.dry_run:
        return 0

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        print("torch/transformers are not installed in this venv. Install with:",
              file=sys.stderr)
        print("  ./llamppl_env/bin/pip install torch transformers safetensors",
              file=sys.stderr)
        return 2

    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        print("MPS unavailable; falling back to CPU.", file=sys.stderr)
        device = "cpu"

    dtype = {"fp32": torch.float32, "fp16": torch.float16,
             "q4_0_sim": torch.float16}[args.precision]

    print(f"\nloading {args.model_dir} ({args.precision}) on {device} ...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=dtype)
    if args.precision == "q4_0_sim":
        n = apply_q4_0_sim(model)
        print(f"  q4_0 simulation applied to {n} linear layers")
    model.to(device).eval()
    print(f"  loaded in {time.perf_counter() - t0:.1f}s")

    n_vocab = model.config.vocab_size
    vocab_strings = hf_token_strings(tokenizer, n_vocab)

    if args.validate_vocab:
        print("\nvalidating tokenizer strings against ggml (R2) ...")
        v = validate_vocab(vocab_strings, args.vocab_mismatch_tol,
                           Path(args.validate_against_ggml or args.ggml_ref or ""))
        print(f"  {v}")
        if not v.get("ok"):
            print("\nREFUSING TO RUN: the oracle and the arms would be enforcing "
                  "different constraints. Re-run with --no-validate-vocab only "
                  "if you have understood why they differ.", file=sys.stderr)
            return 3

    ggml_check = None
    if args.validate_against_ggml:
        print("\nvalidating q4_0_sim against real ggml q4_0 (R1) ...")
        ggml_check = compare_against_ggml(
            model, Path(args.validate_against_ggml), device, args.ggml_kl_tol
        )
        print(f"  prefixes           : {ggml_check['n_prefixes']}")
        print(f"  mean KL(ggml||sim) : {ggml_check['mean_kl']:.6f} nats")
        print(f"  max  KL(ggml||sim) : {ggml_check['max_kl']:.6f} nats "
              f"(tol {args.ggml_kl_tol})")
        print(f"  top-1 agreement    : {ggml_check['top1_agree_frac']:.3f}")
        print(f"  mean top-16 overlap: {ggml_check['mean_top16_overlap']:.1f}/16")
        if not ggml_check["ok"]:
            print("\nREFUSING TO RUN: the simulated quantisation diverges from the "
                  "model the arms actually use by more than --ggml-kl-tol, so the "
                  "oracle would not be ground truth for those arms.",
                  file=sys.stderr)
            return 4

    prompt_ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        prompt_logits = model(prompt_ids).logits[0, -1, :].float().cpu().numpy()
    if args.full_vocab:
        vprime = list(range(n_vocab))
    elif args.vprime_mode == "plain" or args.no_constraint:
        vprime = build_restricted_vocab_plain(prompt_logits, args.branch)
    else:
        vprime = build_restricted_vocab(prompt_logits, vocab_strings,
                                        args.branch, apply_constraint=True)
    vprime_strings = [vocab_strings[i] for i in vprime]
    if len(vprime) <= 64:
        print(f"\nV' ({len(vprime)} tokens): {vprime_strings}")
    else:
        print(f"\nV' ({len(vprime)} tokens, FULL VOCABULARY -- no truncation)")
    print(f"prompt: {prompt_ids.shape[1]} tokens")

    activity = constraint_activity(vprime_strings)
    print(f"constraint activity: rejects {activity['n_rejected']}/"
          f"{activity['n_pairs']} (state, token) pairs "
          f"({activity['reject_fraction']:.1%}); "
          f"{activity['n_alpha_initial']}/{len(vprime_strings)} tokens are "
          f"alpha-initial")
    if not activity["active"] and not args.no_constraint \
            and not args.allow_inactive_constraint:
        print("\nREFUSING TO RUN: the constraint rejects nothing on this V', so "
              "the enumeration would measure V'-truncation bias only and report "
              "it as constraint bias. Choose a prompt whose likely continuations "
              "are word-internal (alpha-initial), raise --branch, or pass "
              "--allow-inactive-constraint if that is genuinely what you want.",
              file=sys.stderr)
        return 5
    print()

    print("enumerating ...")
    t0 = time.perf_counter()
    res = enumerate_trellis(model, tokenizer, args, vprime, vprime_strings, device)
    wall = time.perf_counter() - t0
    print(f"enumeration done in {wall:.1f}s")

    if args.kl_only:
        lq, sf, leaked = finalize_marginalized(
            model, args, res["frontier"], vprime, vprime_strings,
            res["masks"], device, res["prompt_ids"])
        summary = analyse_marginalized(lq, sf, leaked, args.strict)
    else:
        summary = analyse(res, args.strict)
    print_report(summary, args)

    out = Path(args.output_dir)
    npz = out / f"exact_oracle_{tag}.npz"
    if args.kl_only:
        np.savez_compressed(npz, vprime=np.array(vprime, dtype=np.int32))
        npz_note = " (kl-only: no leaf arrays)"
    else:
        npz_note = ""
        np.savez_compressed(
            npz,
            sequences=res["sequences"],
            log_p_unnorm=res["log_p_unnorm"],
            log_q_local=res["log_q_local"],
            log_S=res["log_S"],
            vprime=np.array(vprime, dtype=np.int32),
        )
    meta = {
        "summary": summary,
        # Kept with the result: the quantisation gap bounds how much of the KL
        # could be artefact, so the number must travel with the number it bounds.
        "ggml_validation": ggml_check,
        "args": vars(args),
        "vprime": vprime,
        "vprime_strings": vprime_strings,
        "wall_time_s": wall,
        "cost_estimate": est,
        "level_stats": res["stats"],
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    (out / f"exact_oracle_{tag}.json").write_text(json.dumps(meta, indent=2))
    print(f"\nNPZ  -> {npz}{npz_note}")
    print(f"JSON -> {out / f'exact_oracle_{tag}.json'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
