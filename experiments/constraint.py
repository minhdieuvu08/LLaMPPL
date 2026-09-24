#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
constraint.py
=============

The word-length constraint, in one place, with NO dependencies.

Why this module exists
----------------------
`can_follow` defines the target distribution. If the benchmark arms and the
exact oracle ever disagree about which tokens are legal, the oracle becomes
ground truth for a *different problem* than the one being measured, and nothing
downstream would reveal it -- the KL would simply be wrong, silently.

So there is exactly one definition and everything imports it. It deliberately
depends on nothing: `constrained_decoding_bias.py` and `bridge_generation.py`
run in llamppl_env (ggml), while `exact_oracle_mps.py` runs in oracle_env
(PyTorch/MPS, no llamppl). A shared definition that imported llamppl could not
be used by the oracle, and copying it back is precisely the drift this guards
against.

Semantics are preserved verbatim from examples/constraints.py, including its
quirks. In particular `can_follow` inspects `str_so_far.split()[-1]`, which
after a trailing space still reports the *previous* word rather than an empty
one. That is not fixed here: the arms' published results were produced under
this behaviour, so the oracle must reproduce it exactly.
"""

from __future__ import annotations


def can_follow(str_so_far, s) -> bool:
    """Every word must be at most 5 characters long. (examples/constraints.py)

    `s` may be a `llamppl.Token` or a plain `str`; duck-typed via `str()` so
    this module stays import-free.
    """
    if not isinstance(s, str):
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
