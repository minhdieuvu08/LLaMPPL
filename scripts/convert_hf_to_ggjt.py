#!/usr/bin/env python3
"""Convert a HF LLaMA-architecture model to the ggjt v1 f16 format read by the
vendored llama.cpp (commit 068a0a9), which predates GGUF.

The vendored llama.cpp only implements multi-head attention: it reshapes wk/wv
to (n_embd/n_head, n_head) and sizes the KV cache from n_embd.  Models that use
grouped-query attention (num_key_value_heads < num_attention_heads, e.g.
TinyLlama-1.1B) are therefore materialized here: each KV head is repeated
n_head // n_head_kv times, which is exactly what HF's repeat_kv does at
runtime, so the result is numerically identical -- just larger on disk.

Run the resulting f16 file through llama.cpp's `quantize` to get ggjt v2 q4_0.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from sentencepiece import SentencePieceProcessor

FTYPE_F32 = 0
FTYPE_F16 = 1
GGML_FILE_TYPE_MOSTLY_F16 = 1


def permute(w: np.ndarray, n_head: int) -> np.ndarray:
    """HF stores rotary halves split; ggml expects them interleaved."""
    return (w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:])
             .swapaxes(1, 2)
             .reshape(w.shape))


def expand_kv(w: np.ndarray, n_head: int, n_head_kv: int) -> np.ndarray:
    """Materialize repeat_kv: (n_head_kv*hd, n_embd) -> (n_head*hd, n_embd)."""
    if n_head == n_head_kv:
        return w
    head_dim = w.shape[0] // n_head_kv
    return np.repeat(w.reshape(n_head_kv, head_dim, w.shape[1]),
                     n_head // n_head_kv, axis=0).reshape(n_head * head_dim, w.shape[1])


def solve_n_mult(n_embd: int, n_ff: int) -> int:
    """llama.cpp derives n_ff from n_mult; invert that to store the right n_mult."""
    base = 2 * (4 * n_embd) // 3
    for n_mult in range(1, 8193):
        if ((base + n_mult - 1) // n_mult) * n_mult == n_ff:
            return n_mult
    raise SystemExit(f"no n_mult yields n_ff={n_ff} for n_embd={n_embd}")


def sentencepiece_tokens(path: Path):
    """Byte-identical to convert.py's SentencePieceVocab."""
    sp = SentencePieceProcessor(str(path))
    for i in range(sp.vocab_size()):
        if sp.is_unknown(i):
            text = " ⁇ ".encode("utf-8")
        elif sp.is_control(i):
            text = b""
        elif sp.is_byte(i):
            piece = sp.id_to_piece(i)
            if len(piece) != 6:
                raise Exception(f"Invalid token: {piece}")
            text = struct.pack("B", int(piece[3:-1], 16))
        else:
            text = sp.id_to_piece(i).replace("▁", " ").encode("utf-8")
        yield text, sp.get_score(i)


class OutputFile:
    def __init__(self, path: Path):
        self.fout = open(path, "wb")

    def write_header(self, p: dict) -> None:
        self.fout.write(b"ggjt"[::-1])
        self.fout.write(struct.pack("8i", 1, p["n_vocab"], p["n_embd"], p["n_mult"],
                                    p["n_head"], p["n_layer"],
                                    p["n_embd"] // p["n_head"],
                                    GGML_FILE_TYPE_MOSTLY_F16))

    def write_vocab(self, tokens) -> int:
        n = 0
        for text, score in tokens:
            self.fout.write(struct.pack("i", len(text)))
            self.fout.write(text)
            self.fout.write(struct.pack("f", score))
            n += 1
        return n

    def write_tensor(self, name: str, arr: np.ndarray) -> None:
        sname = name.encode("utf-8")
        ftype = FTYPE_F16 if arr.dtype == np.float16 else FTYPE_F32
        self.fout.write(struct.pack("iii", arr.ndim, len(sname), ftype))
        # ggml stores dims fastest-varying first, i.e. reversed from numpy
        self.fout.write(struct.pack("i" * arr.ndim, *arr.shape[::-1]))
        self.fout.write(sname)
        self.fout.seek((self.fout.tell() + 31) & -32)
        arr.tofile(self.fout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("outfile", type=Path)
    args = ap.parse_args()

    cfg = json.loads((args.model_dir / "config.json").read_text())
    n_embd = cfg["hidden_size"]
    n_head = cfg["num_attention_heads"]
    n_head_kv = cfg.get("num_key_value_heads", n_head)
    n_layer = cfg["num_hidden_layers"]
    n_mult = solve_n_mult(n_embd, cfg["intermediate_size"])
    params = {"n_vocab": cfg["vocab_size"], "n_embd": n_embd, "n_mult": n_mult,
              "n_head": n_head, "n_layer": n_layer}

    print(f"n_embd={n_embd} n_head={n_head} n_head_kv={n_head_kv} n_layer={n_layer} "
          f"n_mult={n_mult} (n_ff={cfg['intermediate_size']}) n_rot={n_embd // n_head}")
    if n_head_kv != n_head:
        print(f"GQA detected: expanding K/V {n_head_kv} -> {n_head} heads for MHA-only llama.cpp")

    st = safe_open(str(args.model_dir / "model.safetensors"), framework="pt")

    def get(name: str, to_f16: bool = True) -> np.ndarray:
        t = st.get_tensor(name)
        t = t.to(torch.float16 if to_f16 else torch.float32)
        arr = t.numpy()
        if to_f16 and not np.isfinite(arr).all():
            raise SystemExit(f"{name}: overflow converting to f16")
        return arr

    of = OutputFile(args.outfile)
    of.write_header(params)
    n_tok = of.write_vocab(sentencepiece_tokens(args.model_dir / "tokenizer.model"))
    if n_tok != params["n_vocab"]:
        raise SystemExit(f"vocab mismatch: tokenizer has {n_tok}, config says {params['n_vocab']}")
    print(f"Wrote vocab ({n_tok} tokens)")

    of.write_tensor("tok_embeddings.weight", get("model.embed_tokens.weight"))
    of.write_tensor("norm.weight", get("model.norm.weight", to_f16=False))
    of.write_tensor("output.weight", get("lm_head.weight"))

    for i in range(n_layer):
        pre = f"model.layers.{i}"
        wq = permute(get(f"{pre}.self_attn.q_proj.weight"), n_head)
        wk = permute(expand_kv(get(f"{pre}.self_attn.k_proj.weight"), n_head, n_head_kv), n_head)
        wv = expand_kv(get(f"{pre}.self_attn.v_proj.weight"), n_head, n_head_kv)
        of.write_tensor(f"layers.{i}.attention.wq.weight", wq)
        of.write_tensor(f"layers.{i}.attention.wk.weight", wk)
        of.write_tensor(f"layers.{i}.attention.wv.weight", wv)
        of.write_tensor(f"layers.{i}.attention.wo.weight", get(f"{pre}.self_attn.o_proj.weight"))
        of.write_tensor(f"layers.{i}.attention_norm.weight",
                        get(f"{pre}.input_layernorm.weight", to_f16=False))
        of.write_tensor(f"layers.{i}.feed_forward.w1.weight", get(f"{pre}.mlp.gate_proj.weight"))
        of.write_tensor(f"layers.{i}.feed_forward.w2.weight", get(f"{pre}.mlp.down_proj.weight"))
        of.write_tensor(f"layers.{i}.feed_forward.w3.weight", get(f"{pre}.mlp.up_proj.weight"))
        of.write_tensor(f"layers.{i}.ffn_norm.weight",
                        get(f"{pre}.post_attention_layernorm.weight", to_f16=False))
        print(f"[{i + 1}/{n_layer}] layer written")

    of.fout.close()
    print(f"Done: {args.outfile} ({args.outfile.stat().st_size / 1e9:.2f} GB, ggjt v1 f16)")


if __name__ == "__main__":
    main()
