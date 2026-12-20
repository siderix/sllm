#!/usr/bin/env python3
"""
SLLM — Interactive FPGA SLM/LLM Terminal UI (AMD RFSoC 4x2).

Select a quantized model, watch weights stream into PS + PL DDR4, switch decode
and AXI burst modes on the fly, and chat with live hardware telemetry over SSH.
Uses Python 3 stdlib only (`--mock` is reserved strictly for offline UI testing).
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import fcntl
import json
import math
import mmap
import os
import queue
import random
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
import tty
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Hardware Identity & Constants (matching rtl/sllm_fabric.v)
# ---------------------------------------------------------------------------

HW_BANNER = "AMD RFSoC 4x2 (XCZU48DR) · Powered by Siderix"
PEAK_DUAL_DDR4_GBS = 38.4  # 19.2 GB/s PS DDR4 (4x128b HP) + 19.2 GB/s PL DDR4 (512b MIG @ 300 MHz)
PAGE_BYTES = 2 << 20
SLLM_MAGIC = 0x534C_4C31  # "SLL1"
SLLM_MAGICS = (0x534C_4C31, 0x5353_4C31)
CAPS_SWING_BIT = 1 << 8

# Verified AXI4 Burst / Queue Profiles (written directly to REG_PS_CFG / REG_PL_CFG)
BURST_PROFILES: List[Tuple[str, str, int, int, int, float]] = [
    # (id, display_label, ps_arlen, pl_arlen, max_out, mock_bw_scale)
    ("peak", "Dual-DDR4 Peak (ARLEN=63, Q=8)", 63, 63, 8, 1.00),
    ("afi", "PS AFI Baseline (ARLEN=15, Q=8)", 15, 63, 8, 0.84),
    ("short", "Short Burst (ARLEN=15, Q=4)", 15, 15, 4, 0.66),
]

DECODE_MODES: List[Tuple[str, str]] = [
    ("greedy", "Greedy (Bit-Exact ARGMAX)"),
    ("sampling", "Sampling (HW TOPK64)"),
]

PROMPT_MODES: List[Tuple[str, str]] = [
    ("chat", "Chat"),
    ("completion", "Completion"),
    ("bench32", "Bench 32:32"),
]

CURATED_PROMPTS: List[Tuple[str, str, str]] = [
    (
        "Gutenberg Printing Press",
        "completion",
        "The invention of the printing press by Johannes Gutenberg in the fifteenth century transformed human knowledge because",
    ),
    (
        "Dual-DDR4 FPGA Architecture",
        "chat",
        "Explain concisely why splitting quantized LLM weights across PS DDR4 and PL DDR4 nearly doubles single-token decode throughput on an FPGA.",
    ),
    (
        "Code Generation (Python)",
        "chat",
        "Write a compact Python class for an O(1) sliding window moving average with fixed capacity.",
    ),
    (
        "Bandwidth Arithmetic",
        "chat",
        "A 512-bit AXI bus runs at 300 MHz alongside four 128-bit HP ports. Calculate the combined peak memory bandwidth in GB/s step by step.",
    ),
    (
        "Bench 32:32 Deterministic",
        "bench32",
        "Run deterministic 32-token prefill + 32-token decode hardware throughput benchmark.",
    ),
]

SPARK_CHARS = "▁▂▃▄▅▆▇█"
SPINNER_CHARS = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

# ---------------------------------------------------------------------------
# ANSI Styling & Display-Width Safe Layout Primitives
# ---------------------------------------------------------------------------

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class Theme:
    """Refined obsidian hardware studio palette (truecolor with 256-color fallback)."""

    def __init__(self, truecolor: bool = True) -> None:
        fg = lambda r, g, b, c: f"\x1b[38;2;{r};{g};{b}m" if truecolor else f"\x1b[38;5;{c}m"
        bg = lambda r, g, b, c: f"\x1b[48;2;{r};{g};{b}m" if truecolor else f"\x1b[48;5;{c}m"
        self.reset, self.bold, self.dim = "\x1b[0m", "\x1b[1m", "\x1b[2m"
        self.text, self.sub, self.muted = fg(226, 232, 240, 254), fg(148, 163, 184, 248), fg(100, 116, 139, 243)
        self.border, self.cyan, self.emerald = fg(51, 65, 85, 239), fg(34, 211, 238, 45), fg(52, 211, 153, 42)
        self.amber, self.rose, self.indigo = fg(251, 191, 36, 214), fg(251, 113, 133, 204), fg(129, 140, 248, 105)
        self.bg_base, self.bg_panel, self.bg_sel = bg(11, 15, 23, 233), bg(17, 24, 39, 234), bg(19, 42, 52, 23)
        self.bg_pill_em, self.bg_pill_am = bg(6, 78, 59, 22), bg(120, 53, 15, 94)
        self.bg_pill_cy, self.bg_pill_ro = bg(14, 74, 96, 24), bg(136, 19, 55, 88)


def char_width(ch: str) -> int:
    if ord(ch) < 32 or ord(ch) == 127:
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def vis_len(s: str) -> int:
    plain = ANSI_RE.sub("", s)
    return sum(char_width(ch) for ch in plain)


def clip_ansi(s: str, max_cols: int, ellipsis: str = "…") -> str:
    """Truncate a string containing ANSI escapes to <= max_cols visible columns."""
    if max_cols <= 0:
        return ""
    if vis_len(s) <= max_cols:
        return s
    out: List[str] = []
    cols = 0
    limit = max(0, max_cols - (1 if ellipsis and max_cols >= 2 else 0))
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "\x1b":
            m = ANSI_RE.match(s, i)
            if m:
                out.append(m.group(0))
                i = m.end()
                continue
        w = char_width(s[i])
        if cols + w > limit:
            break
        out.append(s[i])
        cols += w
        i += 1
    if ellipsis and max_cols >= 2:
        out.append(ellipsis)
    out.append("\x1b[0m")
    return "".join(out)


def pad_ansi(s: str, width: int, fill_bg: str = "") -> str:
    clipped = clip_ansi(s, width)
    rem = max(0, width - vis_len(clipped))
    if rem == 0:
        return clipped
    return f"{clipped}{fill_bg}{' ' * rem}"


def wrap_plain(text: str, width: int) -> List[str]:
    """Word-wrap plain text preserving explicit newlines, respecting cell width."""
    if width <= 4:
        return [text[: max(1, width)]]
    lines: List[str] = []
    for para in text.split("\n"):
        if not para:
            lines.append("")
            continue
        cur = ""
        cur_w = 0
        for tok in re.split(r"(\s+)", para):
            if not tok:
                continue
            tw = sum(char_width(c) for c in tok)
            if cur_w + tw <= width:
                cur += tok
                cur_w += tw
            elif tw > width:
                if cur.strip():
                    lines.append(cur.rstrip())
                    cur, cur_w = "", 0
                for ch in tok:
                    cw = char_width(ch)
                    if cur_w + cw > width:
                        lines.append(cur)
                        cur, cur_w = ch, cw
                    else:
                        cur += ch
                        cur_w += cw
            else:
                lines.append(cur.rstrip())
                cur = tok.lstrip()
                cur_w = sum(char_width(c) for c in cur)
        if cur or not lines:
            lines.append(cur)
    return lines or [""]


def render_box(
    title: str,
    body_lines: Sequence[str],
    width: int,
    height: int,
    th: Theme,
    border_fg: Optional[str] = None,
    right_title: str = "",
    fill_bg: Optional[str] = None,
) -> List[str]:
    """Render a crisp rounded Unicode box of exact (height x width) cells."""
    inner_w = max(2, width - 2)
    inner_h = max(0, height - 2)
    bfg = border_fg or th.border
    bg = th.bg_base if fill_bg is None else fill_bg

    # Top border with optional left title and right title
    t_str = f" {title} " if title else ""
    rt_str = f" {right_title} " if right_title else ""
    t_len = vis_len(t_str)
    rt_len = vis_len(rt_str)
    if t_len + rt_len + 2 > inner_w:
        rt_str = ""
        rt_len = 0
        t_str = clip_ansi(t_str, max(0, inner_w - 2))
        t_len = vis_len(t_str)
    mid_fill = max(0, inner_w - t_len - rt_len - (1 if t_str else 0) - (1 if rt_str else 0))
    top = (
        f"{bg}{bfg}╭"
        + (f"─{t_str}{bg}{bfg}" if t_str else "")
        + ("─" * mid_fill)
        + (f"{rt_str}{bg}{bfg}─" if rt_str else "")
        + f"╮{th.reset}"
    )

    rows = [top]
    for i in range(inner_h):
        raw = body_lines[i] if i < len(body_lines) else ""
        content = pad_ansi(f"{bg}{th.text}{raw}", inner_w, bg)
        rows.append(f"{bg}{bfg}│{content}{bg}{bfg}│{th.reset}")

    rows.append(f"{bg}{bfg}╰{'─' * inner_w}╯{th.reset}")
    return rows[:height]


def make_bar(frac: float, width: int, fill_fg: str, empty_fg: str, bg: str) -> str:
    frac = max(0.0, min(1.0, frac))
    filled = int(round(frac * width))
    return f"{bg}{fill_fg}{'█' * filled}{empty_fg}{'░' * (width - filled)}"


def make_split_bar(frac_a: float, width: int, fg_a: str, fg_b: str, bg: str) -> str:
    frac_a = max(0.0, min(1.0, frac_a))
    na = int(round(frac_a * width))
    nb = max(0, width - na)
    return f"{bg}{fg_a}{'█' * na}{fg_b}{'█' * nb}"


def make_sparkline(values: Sequence[float], width: int) -> str:
    if width <= 0:
        return ""
    if not values:
        return "·" * width
    tail = list(values[-width:])
    lo = min(tail)
    hi = max(tail)
    span = hi - lo
    chars: List[str] = []
    for v in tail:
        if span < 1e-6:
            idx = 4
        else:
            idx = int(round(((v - lo) / span) * (len(SPARK_CHARS) - 1)))
        chars.append(SPARK_CHARS[max(0, min(len(SPARK_CHARS) - 1, idx))])
    pad = " " * max(0, width - len(chars))
    return pad + "".join(chars)


# ---------------------------------------------------------------------------
# Pure-Python HuggingFace `tokenizer.json` Support (with `tokenizers` fast path)
# ---------------------------------------------------------------------------


def _gpt2_bytes_to_unicode() -> Tuple[Dict[int, str], Dict[str, int]]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b


_B2U, _U2B = _gpt2_bytes_to_unicode()
_BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
_GPT2_PRE_RE = re.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


class HfBpeTokenizer:
    """
    Lightweight HuggingFace `tokenizer.json` encoder/decoder.
    Uses the Rust `tokenizers` package when available; otherwise parses `tokenizer.json`
    in pure Python supporting BOTH ByteLevel BPE (Llama 3, Mistral Nemo, Qwen 3) and
    Metaspace/Replace + ByteFallback BPE (Mistral 7B v0.3, Gemma 4).
    """

    def __init__(self, tok_path: Optional[Path] = None, vocab_size: int = 32768) -> None:
        self.path = tok_path
        self.backend_name = "fallback-ascii"
        self._hf_tok = None
        self.vocab: Dict[str, int] = {}
        self.id_to_piece: Dict[int, str] = {}
        self.special_ids: set = set()
        self.added_tokens: Dict[str, int] = {}
        self._added_re: Optional[re.Pattern] = None
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        self.mode = "bytelevel"  # "bytelevel" or "metaspace"
        self.prepend_space = False
        self.strip_leading_space = False
        self.bos_id: Optional[int] = None
        self.eos_ids: set = set()
        self.vocab_size = vocab_size
        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}

        if tok_path and tok_path.exists():
            self._load(tok_path)

    def _load(self, tok_path: Path) -> None:
        # Read generation_config.json / tokenizer_config.json for BOS/EOS metadata
        parent = tok_path.parent
        gcfg = {}
        tcfg = {}
        if (parent / "generation_config.json").exists():
            try:
                gcfg = json.loads((parent / "generation_config.json").read_text())
            except Exception:
                pass
        if (parent / "tokenizer_config.json").exists():
            try:
                tcfg = json.loads((parent / "tokenizer_config.json").read_text())
            except Exception:
                pass

        # Always inspect minimal JSON structure for special tokens & decoder metadata
        data = json.loads(tok_path.read_text())
        model = data.get("model", {})
        self.vocab = dict(model.get("vocab", {}))
        self.id_to_piece = {int(v): k for k, v in self.vocab.items()}
        for a in data.get("added_tokens", []):
            tid = int(a["id"])
            content = a["content"]
            self.added_tokens[content] = tid
            self.id_to_piece[tid] = content
            self.vocab[content] = tid
            if a.get("special", False):
                self.special_ids.add(tid)
        self.vocab_size = max(self.vocab_size, len(self.id_to_piece))

        # Determine BOS / EOS / EOT IDs
        bos = gcfg.get("bos_token_id")
        if isinstance(bos, int):
            self.bos_id = bos
        else:
            bt = tcfg.get("bos_token")
            if isinstance(bt, dict):
                bt = bt.get("content")
            if isinstance(bt, str) and bt in self.vocab:
                self.bos_id = self.vocab[bt]

        eos = gcfg.get("eos_token_id")
        if isinstance(eos, int):
            self.eos_ids.add(eos)
        elif isinstance(eos, list):
            for x in eos:
                if isinstance(x, int):
                    self.eos_ids.add(x)
        for key in ("eos_token", "eot_token"):
            et = tcfg.get(key)
            if isinstance(et, dict):
                et = et.get("content")
            if isinstance(et, str) and et in self.vocab:
                self.eos_ids.add(self.vocab[et])
        for tok_s in ("<|eot_id|>", "<|im_end|>", "<|endoftext|>", "<turn|>", "</s>", "<eos>"):
            if tok_s in self.vocab:
                self.eos_ids.add(self.vocab[tok_s])

        # Try HuggingFace Rust `tokenizers` library first if installed
        try:
            from tokenizers import Tokenizer as _RustTokenizer  # type: ignore

            self._hf_tok = _RustTokenizer.from_file(str(tok_path))
            self.backend_name = "hf-tokenizers"
            return
        except Exception:
            self._hf_tok = None

        # Pure-Python BPE path
        self.backend_name = "pure-python-bpe"
        dec = data.get("decoder") or {}
        dec_types: List[str] = []
        if isinstance(dec, dict):
            if dec.get("type") == "Sequence":
                for sub in dec.get("decoders", []):
                    if isinstance(sub, dict):
                        dec_types.append(sub.get("type", ""))
                        if sub.get("type") == "Strip" and sub.get("content") == " " and sub.get("start", 0) > 0:
                            self.strip_leading_space = True
            else:
                dec_types.append(dec.get("type", ""))

        if "ByteLevel" in dec_types:
            self.mode = "bytelevel"
        else:
            self.mode = "metaspace"
            pre = data.get("pre_tokenizer") or {}
            if isinstance(pre, dict) and pre.get("type") == "Metaspace":
                self.prepend_space = pre.get("prepend_scheme", "always") != "never"

        merges = model.get("merges", [])
        ranks: Dict[Tuple[str, str], int] = {}
        for idx, m in enumerate(merges):
            if isinstance(m, list) and len(m) == 2:
                ranks[(m[0], m[1])] = idx
            elif isinstance(m, str):
                sp = m.find(" ")
                if sp > 0:
                    ranks[(m[:sp], m[sp + 1 :])] = idx
        self.merge_ranks = ranks

        if self.added_tokens:
            # Longest-first regex for special/control tokens
            ordered = sorted(self.added_tokens.keys(), key=len, reverse=True)
            self._added_re = re.compile("(" + "|".join(re.escape(s) for s in ordered) + ")")

    def _bpe(self, token: str) -> Tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        if len(word) <= 1:
            res = tuple(word)
            self._bpe_cache[token] = res
            return res
        ranks = self.merge_ranks
        while len(word) > 1:
            best_rank = 1 << 30
            best_pair: Optional[Tuple[str, str]] = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged: List[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i + 1 < n and word[i] == a and word[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
        res = tuple(word)
        if len(self._bpe_cache) < 16384:
            self._bpe_cache[token] = res
        return res

    def _encode_chunk_pure(self, text: str, is_start: bool) -> List[int]:
        if not text:
            return []
        ids: List[int] = []
        if self.mode == "bytelevel":
            for piece in _GPT2_PRE_RE.findall(text):
                bstr = "".join(_B2U[b] for b in piece.encode("utf-8"))
                for sub in self._bpe(bstr):
                    tid = self.vocab.get(sub)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        for ch in sub:
                            t2 = self.vocab.get(ch)
                            if t2 is not None:
                                ids.append(t2)
        else:
            s = text.replace(" ", "▁")
            if is_start and self.prepend_space and not s.startswith("▁"):
                s = "▁" + s
            # Split gently on spaces/newlines for tractable BPE sequences
            for seg in re.findall(r"▁?[^▁\n]+|\n+|▁+", s):
                for sub in self._bpe(seg):
                    tid = self.vocab.get(sub)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        for b in sub.replace("▁", " ").encode("utf-8"):
                            bt = self.vocab.get(f"<0x{b:02X}>")
                            if bt is not None:
                                ids.append(bt)
        return ids

    def encode(self, text: str, add_bos: bool = False) -> List[int]:
        if not self.vocab and self._hf_tok is None:
            # Fallback ASCII encoder when no tokenizer.json exists (e.g., synthetic mock model)
            out = [1] if add_bos else []
            out.extend((ord(c) % max(256, self.vocab_size - 4)) + 4 for c in text)
            return out

        if self._hf_tok is not None:
            ids = list(self._hf_tok.encode(text, add_special_tokens=False).ids)
            if add_bos and self.bos_id is not None and (not ids or ids[0] != self.bos_id):
                ids.insert(0, self.bos_id)
            return ids

        ids: List[int] = []
        if add_bos and self.bos_id is not None:
            ids.append(self.bos_id)
        if self._added_re is not None:
            parts = self._added_re.split(text)
        else:
            parts = [text]
        first_text = True
        for part in parts:
            if not part:
                continue
            if part in self.added_tokens:
                ids.append(self.added_tokens[part])
            else:
                ids.extend(self._encode_chunk_pure(part, is_start=first_text))
                first_text = False
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        if not self.id_to_piece and self._hf_tok is None:
            return "".join(chr(32 + (t % 94)) for t in ids if t >= 4)

        if self._hf_tok is not None:
            return self._hf_tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

        pieces: List[str] = []
        for tid in ids:
            if skip_special_tokens and tid in self.special_ids:
                continue
            p = self.id_to_piece.get(int(tid))
            if p is not None:
                pieces.append(p)

        if self.mode == "bytelevel":
            raw = bytearray()
            for p in pieces:
                for ch in p:
                    b = _U2B.get(ch)
                    if b is not None:
                        raw.append(b)
                    else:
                        raw.extend(ch.encode("utf-8"))
            return raw.decode("utf-8", errors="replace")

        # Metaspace / Replace("▁" -> " ") + ByteFallback (<0xHH>)
        raw = bytearray()
        for p in pieces:
            m = _BYTE_TOKEN_RE.match(p)
            if m:
                raw.append(int(m.group(1), 16))
            else:
                raw.extend(p.replace("▁", " ").encode("utf-8"))
        text = raw.decode("utf-8", errors="replace")
        if self.strip_leading_space and text.startswith(" "):
            text = text[1:]
        return text

    def decode_delta(self, all_ids: Sequence[int], prev_text: str) -> Tuple[str, str]:
        """Incremental UTF-8-safe streaming delta (never emits broken surrogate chunks)."""
        full = self.decode(all_ids, skip_special_tokens=True)
        # Hold trailing replacement char while multi-byte UTF-8 sequence completes
        safe = full.rstrip("\ufffd") if full.endswith("\ufffd") else full
        if safe.startswith(prev_text):
            return safe[len(prev_text) :], safe
        return safe, safe


def format_prompt_for_model(
    family: str,
    prompt_mode: str,
    user_text: str,
    is_first_turn: bool,
    tok: HfBpeTokenizer,
) -> List[int]:
    """Format prompt text into token IDs respecting family chat template & KV continuity."""
    fam = family.lower()
    if prompt_mode == "completion":
        return tok.encode(user_text, add_bos=is_first_turn)

    # Chat mode with exact family templates
    if "llama" in fam:
        if is_first_turn:
            s = (
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                "You are SLLM running live on an AMD RFSoC 4x2 FPGA. Be clear and concise.<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\n{user_text}<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        else:
            s = (
                f"<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_text}<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        return tok.encode(s, add_bos=False)

    if "qwen" in fam:
        if is_first_turn:
            s = (
                "<|im_start|>system\nYou are SLLM on AMD RFSoC 4x2. Be concise.<|im_end|>\n"
                f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        else:
            s = f"<|im_end|>\n<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return tok.encode(s, add_bos=False)

    if "gemma" in fam:
        if is_first_turn:
            s = f"<bos><|turn>user\n{user_text}<turn|>\n<|turn>model\n"
        else:
            s = f"<turn|>\n<|turn>user\n{user_text}<turn|>\n<|turn>model\n"
        return tok.encode(s, add_bos=False)

    if "mistral" in fam:
        if is_first_turn:
            s = f"<s>[INST] {user_text} [/INST]"
        else:
            s = f"</s>[INST] {user_text} [/INST]"
        return tok.encode(s, add_bos=False)

    return tok.encode(user_text, add_bos=is_first_turn)


# ---------------------------------------------------------------------------
# Model Discovery & `<Family> | <Sizes>` Card Formatter
# ---------------------------------------------------------------------------


@dataclass
class ModelEntry:
    model_id: str
    family_label: str
    size_label: str
    variant_tag: str
    family_raw: str
    pkg_dir: Optional[Path]
    tokenizer_path: Optional[Path]
    num_layers: int
    d_model: int
    d_ff: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    default_ctx: int
    ps_bytes: int
    pl_bytes: int
    gammas_bytes: int
    quant: str
    use_swiglu: bool
    d_ple: int = 0
    is_mock_preset: bool = False

    @property
    def card_title(self) -> str:
        return f"{self.family_label} | {self.size_label}"

    @property
    def total_bytes(self) -> int:
        return self.ps_bytes + self.pl_bytes + self.gammas_bytes

    @property
    def ps_pages(self) -> int:
        return (self.ps_bytes + PAGE_BYTES - 1) // PAGE_BYTES

    @property
    def gqa_str(self) -> str:
        ratio = self.num_q_heads // max(1, self.num_kv_heads)
        return f"{self.num_q_heads}:{self.num_kv_heads} ({ratio}:1)"


def parse_family_and_size(spec: dict, dir_name: str) -> Tuple[str, str, str]:
    """Return `(family_label, size_label, variant_tag)` in owner's `<Family> | <Sizes>` format."""
    name = (spec.get("name") or dir_name).lower()
    fam = (spec.get("family") or "").lower()
    dn = dir_name.lower()

    variant = ""
    for suffix in ("-rate", "-ps1536", "-plonly", "-skew", "-wide"):
        if dn.endswith(suffix):
            variant = suffix.lstrip("-")
            break

    if "llama3" in name or "llama-3" in dn or fam == "llama3":
        if "tiny" in name or "tiny" in dn:
            return "Llama 3", "Tiny", variant
        if "8b" in name or "8b" in dn:
            return "Llama 3", "8B", variant
        return "Llama 3", name.replace("llama3-", "").upper(), variant

    if "mistral" in name or fam == "mistral":
        if "nemo" in name or "12b" in name or "12b" in dn:
            return "Mistral", "Nemo 12B", variant
        if "7b" in name or "7b" in dn:
            return "Mistral", "7B v0.3", variant
        return "Mistral", name.replace("mistral-", "").upper(), variant

    if "qwen" in name or "qwen" in dn or fam.startswith("qwen"):
        m = re.search(r"(\d+(?:\.\d+)?[bm])", name + " " + dn)
        sz = m.group(1).upper() if m else "4B"
        return "Qwen 3", sz, variant

    if "gemma" in name or "gemma" in dn or fam.startswith("gemma"):
        ver = "4" if ("4" in fam or "gemma-4" in dn or "gemma4" in name) else "3"
        m = re.search(r"(e\d+b|\d+(?:\.\d+)?[bm])", name + " " + dn)
        sz = m.group(1).upper() if m else "E2B"
        return f"Gemma {ver}", sz, variant

    return (fam.capitalize() or "SLLM"), name, variant


def find_tokenizer_for_package(pkg_dir: Path, spec: dict, hf_models_dir: Optional[Path]) -> Optional[Path]:
    """Locate `tokenizer.json` inside package dir or matching HF models directory."""
    if (pkg_dir / "tokenizer.json").exists():
        return pkg_dir / "tokenizer.json"
    if not hf_models_dir or not hf_models_dir.exists():
        return None

    name = (spec.get("name") or "").lower()
    dn = pkg_dir.name.lower()
    base_dn = re.sub(r"-(rate|ps1536|plonly|skew)$", "", dn)

    candidates = [
        dn,
        base_dn,
        name,
        name.replace("llama3-", "llama-3-"),
        name.replace("gemma4-", "gemma-4-"),
        base_dn.replace("mistral-7b", "mistral-7b-v0.3"),
    ]
    for c in candidates:
        p = hf_models_dir / c / "tokenizer.json"
        if p.exists():
            return p
    # Fuzzy token match on subdirectory names
    key_tokens = [t for t in re.split(r"[-_]", name) if t and t not in ("v0.3", "rate")]
    for sub in sorted(hf_models_dir.iterdir()):
        if sub.is_dir() and (sub / "tokenizer.json").exists():
            sn = sub.name.lower().replace("-", "")
            if key_tokens and all(kt.replace("-", "") in sn for kt in key_tokens[:2]):
                return sub / "tokenizer.json"
    return None


def discover_models(
    models_dir: Optional[Path],
    hf_models_dir: Optional[Path] = None,
    show_all: bool = False,
    allow_remote: bool = False,
) -> List[ModelEntry]:
    """Auto-discover converted SLLM packages (`manifest.json` + `plan.txt` + weight bins)."""
    if not models_dir or not models_dir.exists():
        return []
    if hf_models_dir is None:
        sibling = models_dir.parent / "models"
        if sibling.exists():
            hf_models_dir = sibling

    entries: List[ModelEntry] = []
    # Support passing either a parent directory of packages OR a single package directory directly
    dirs = [models_dir] if (models_dir / "manifest.json").exists() else sorted(p for p in models_dir.iterdir() if p.is_dir())

    for d in dirs:
        mf = d / "manifest.json"
        if not mf.exists() or not (d / "plan.txt").exists():
            continue
        if not allow_remote and (not (d / "ps_weights.bin").exists() or not (d / "pl_weights.bin").exists()):
            continue
        # Hide single-layer bisect/tiny test packages unless --show-all
        if not show_all and (re.match(r".*-L\d+$", d.name) or "tiny" in d.name.lower()):
            continue
        try:
            m = json.loads(mf.read_text())
            sp = m["spec"]
            fs = m["files"]
        except Exception:
            continue
        fam_lbl, sz_lbl, variant = parse_family_and_size(sp, d.name)
        tok_path = find_tokenizer_for_package(d, sp, hf_models_dir)
        entries.append(
            ModelEntry(
                model_id=d.name,
                family_label=fam_lbl,
                size_label=sz_lbl,
                variant_tag=variant,
                family_raw=str(sp.get("family", "")),
                pkg_dir=d,
                tokenizer_path=tok_path,
                num_layers=int(sp["num_layers"]),
                d_model=int(sp["d_model"]),
                d_ff=int(sp["d_ff"]),
                num_q_heads=int(sp["num_q_heads"]),
                num_kv_heads=int(sp["num_kv_heads"]),
                head_dim=int(sp.get("head_dim_sliding", 128)),
                vocab_size=int(sp["vocab_size"]),
                default_ctx=int(sp.get("default_ctx", 4096)),
                ps_bytes=int(fs["ps_weights.bin"]["bytes"]),
                pl_bytes=int(fs["pl_weights.bin"]["bytes"]),
                gammas_bytes=int(fs.get("gammas.bin", {}).get("bytes", 0)),
                quant=str(m.get("quant", "W4_G128_E6M10")),
                use_swiglu=bool(sp.get("use_swiglu", True)),
                d_ple=int(sp.get("d_ple", 0)),
            )
        )

    # Sort nicely by family order & parameter size, preferring `-rate` variants first
    fam_order = {"Llama 3": 0, "Mistral": 1, "Qwen 3": 2, "Gemma 4": 3}
    entries.sort(
        key=lambda e: (
            fam_order.get(e.family_label, 9),
            e.total_bytes,
            0 if e.variant_tag == "rate" else 1,
            e.model_id,
        )
    )
    return entries


def build_mock_showcase_catalog(hf_models_dir: Optional[Path] = None) -> List[ModelEntry]:
    """Built-in 7-model showcase catalog for `--mock` offline preview when no `--models-dir` is given."""
    specs = [
        ("llama-3-8b-rate", "Llama 3", "8B", "rate", "llama3", 32, 4096, 14336, 32, 8, 128, 128256, 4096, 2_151_659_008, 1_928_048_896, 532_480, True, 0, "llama-3-8b"),
        ("mistral-7b-rate", "Mistral", "7B v0.3", "rate", "mistral", 32, 4096, 14336, 32, 8, 128, 32768, 4096, 2_049_841_152, 1_832_161_280, 532_480, True, 0, "mistral-7b-v0.3"),
        ("mistral-nemo-12b-rate", "Mistral", "Nemo 12B", "rate", "mistral", 40, 5120, 14336, 32, 8, 128, 131072, 4096, 2_411_697_408, 3_720_450_048, 829_440, True, 0, "mistral-nemo-12b"),
        ("qwen3-4b-rate", "Qwen 3", "4B", "rate", "qwen3", 36, 2560, 9728, 32, 8, 128, 151936, 4096, 1_090_519_040, 1_012_924_416, 376_832, True, 0, "qwen3-4b"),
        ("qwen3-8b-rate", "Qwen 3", "8B", "rate", "qwen3", 36, 4096, 12288, 32, 8, 128, 151936, 4096, 2_139_095_040, 1_967_128_576, 598_016, True, 0, "qwen3-8b"),
        ("gemma-4-e2b-rate", "Gemma 4", "E2B", "rate", "gemma4", 35, 1536, 6144, 8, 1, 256, 262144, 4096, 618_659_840, 566_231_040, 294_912, False, 256, "gemma-4-e2b"),
        ("gemma-4-e4b-rate", "Gemma 4", "E4B", "rate", "gemma4", 42, 2560, 10240, 8, 2, 256, 262144, 4096, 1_279_262_720, 1_174_405_120, 524_288, False, 256, "gemma-4-e4b"),
    ]
    out: List[ModelEntry] = []
    for (
        mid, fam_l, sz_l, var, fam_r, nl, dm, dff, nq, nkv, hd, vs, ctx, ps_b, pl_b, gm_b, swiglu, ple, hf_sub
    ) in specs:
        tok_p = (hf_models_dir / hf_sub / "tokenizer.json") if hf_models_dir else None
        if tok_p and not tok_p.exists():
            tok_p = None
        out.append(
            ModelEntry(
                model_id=mid,
                family_label=fam_l,
                size_label=sz_l,
                variant_tag=var,
                family_raw=fam_r,
                pkg_dir=None,
                tokenizer_path=tok_p,
                num_layers=nl,
                d_model=dm,
                d_ff=dff,
                num_q_heads=nq,
                num_kv_heads=nkv,
                head_dim=hd,
                vocab_size=vs,
                default_ctx=ctx,
                ps_bytes=ps_b,
                pl_bytes=pl_b,
                gammas_bytes=gm_b,
                quant="W4_G128_E6M10_BLOCK_INT16",
                use_swiglu=swiglu,
                d_ple=ple,
                is_mock_preset=True,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Runtime State & Honest Hardware Telemetry Structures
# ---------------------------------------------------------------------------


@dataclass
class ModeConfig:
    decode_mode: str = "greedy"  # "greedy" | "sampling"
    temperature: float = 0.7
    top_k: int = 40
    burst_idx: int = 0  # index into BURST_PROFILES
    prompt_mode: str = "chat"  # "chat" | "completion" | "bench32"
    max_new_tokens: int = 96
    ctx_cap: int = 1024

    @property
    def burst(self) -> Tuple[str, str, int, int, int, float]:
        return BURST_PROFILES[self.burst_idx]

    @property
    def decode_label(self) -> str:
        if self.decode_mode == "greedy":
            return "Greedy (ARGMAX)"
        return f"Sampling (TOPK64 T={self.temperature:.1f} k={self.top_k})"

    @property
    def prompt_label(self) -> str:
        for k, v in PROMPT_MODES:
            if k == self.prompt_mode:
                return v
        return self.prompt_mode


@dataclass
class LoadStage:
    index: int
    title: str
    status: str = "pending"  # "pending" | "active" | "done" | "error"
    progress: float = 0.0
    done_mb: float = 0.0
    total_mb: float = 0.0
    rate_mbs: float = 0.0
    elapsed_s: float = 0.0
    detail: str = ""


@dataclass
class TokenTelemetry:
    pos: int
    ctx_cap: int
    token_id: int
    logit: float
    cycles: int
    fabric_ms: float
    wall_ms: float
    embed_ms: float
    host_ms: float
    ps_bytes: int
    pl_bytes: int
    ps_stall_pct: float
    pl_stall_pct: float
    decode_mode: str
    burst_label: str
    is_prefill: bool = False

    @property
    def fabric_tok_s(self) -> float:
        return 1000.0 / max(self.fabric_ms, 1e-6)

    @property
    def wall_tok_s(self) -> float:
        return 1000.0 / max(self.wall_ms, 1e-6)

    @property
    def eff_bw_gbs(self) -> float:
        return (self.ps_bytes + self.pl_bytes) / max(self.fabric_ms * 1e6, 1e-6)

    @property
    def ps_bw_gbs(self) -> float:
        return self.ps_bytes / max(self.fabric_ms * 1e6, 1e-6)

    @property
    def pl_bw_gbs(self) -> float:
        return self.pl_bytes / max(self.fabric_ms * 1e6, 1e-6)

    @property
    def peak_pct(self) -> float:
        return min(100.0, 100.0 * self.eff_bw_gbs / PEAK_DUAL_DDR4_GBS)


@dataclass
class LoadedInfo:
    version_hex: int
    caps_hex: int
    clock_mhz: float
    num_descs: int
    num_segments: int
    kv_base: int
    embed_in_pl: bool
    total_load_s: float
    tokenizer_backend: str


def sample_topk_logits(
    pairs: Sequence[Tuple[int, float]],
    temperature: float,
    top_k: int,
    rng: random.Random,
) -> Tuple[int, float]:
    """Sample from hardware TOPK64 `(token_id, fp32_logit)` entries."""
    valid = [(tid, lg) for tid, lg in pairs if tid >= 0 and math.isfinite(lg)]
    if not valid:
        return 0, 0.0
    valid.sort(key=lambda x: x[1], reverse=True)
    if temperature <= 1e-4 or top_k <= 1:
        return valid[0]
    cand = valid[: max(1, min(top_k, len(valid)))]
    inv_t = 1.0 / max(temperature, 1e-4)
    m = cand[0][1]
    weights = [math.exp((lg - m) * inv_t) for _, lg in cand]
    tot = sum(weights)
    if tot <= 0.0 or not math.isfinite(tot):
        return cand[0]
    r = rng.random() * tot
    acc = 0.0
    for (tid, lg), w in zip(cand, weights):
        acc += w
        if r <= acc:
            return tid, lg
    return cand[-1]


# ---------------------------------------------------------------------------
# Backend Interface: MockSllmBackend & LiveSllmBackend
# ---------------------------------------------------------------------------

ProgressFn = Callable[[int, str, float, float, float, float, float, str], None]


class BaseSllmBackend:
    is_mock: bool = False

    def __init__(self, clock_mhz: float = 300.0) -> None:
        self.clock_mhz = clock_mhz
        self.active_model: Optional[ModelEntry] = None
        self.tokenizer: HfBpeTokenizer = HfBpeTokenizer()
        self.loaded_info: Optional[LoadedInfo] = None
        self.pos: int = 0
        self.ctx_cap: int = 1024
        self.rng = random.Random(42)

    def load_model(self, model: ModelEntry, mode: ModeConfig, cb: ProgressFn) -> LoadedInfo:
        raise NotImplementedError

    def apply_mode(self, mode: ModeConfig) -> None:
        raise NotImplementedError

    def step(self, token_id: int, mode: ModeConfig, is_prefill: bool = False) -> TokenTelemetry:
        raise NotImplementedError

    def reset_kv(self) -> None:
        self.pos = 0

    def close(self) -> None:
        self.active_model = None
        self.loaded_info = None


class MockSllmBackend(BaseSllmBackend):
    """Offline preview & PTY test backend derived from each model's actual manifest footprint."""

    is_mock = True

    _DEMO_REPLIES = [
        (
            " movable metal type made books affordable, reproducible, and fast to distribute across Europe. "
            "Standardized editions accelerated scientific collaboration, literacy, and the preservation of "
            "technical diagrams. On AMD RFSoC 4x2, SLLM streams W4-g128 weights simultaneously from PS DDR4 "
            "and PL DDR4 at 300 MHz so every token reads the full checkpoint in a single memory pass."
        ),
        (
            "Splitting quantized weights 50/50 across PS DDR4 (4×128-bit HP0–HP3) and PL DDR4 (512-bit MIG) "
            "activates two independent 19.2 GB/s memory controllers in parallel for 38.4 GB/s aggregate peak. "
            "Because B=1 autoregressive decode is bandwidth-bound, dual-channel streaming directly multiplies "
            "tok/s without increasing DSP count or clock frequency."
        ),
        (
            "Here is a minimal O(1) sliding window moving average in Python:\n"
            "  from collections import deque\n"
            "  class MovingAvg:\n"
            "      def __init__(self, cap): self.q, self.cap, self.tot = deque(), cap, 0.0\n"
            "      def push(self, x):\n"
            "          if len(self.q) == self.cap: self.tot -= self.q.popleft()\n"
            "          self.q.append(x); self.tot += x; return self.tot / len(self.q)"
        ),
    ]

    def __init__(self, clock_mhz: float = 300.0, fast_mock: bool = False) -> None:
        super().__init__(clock_mhz)
        self.fast_mock = fast_mock
        self._stream_ids: List[int] = []
        self._stream_cursor: int = 0
        self._reply_idx: int = 0

    def load_model(self, model: ModelEntry, mode: ModeConfig, cb: ProgressFn) -> LoadedInfo:
        t_all = time.monotonic()
        self.close()
        step_sleep = 0.035 if self.fast_mock else 0.055
        n_ticks = 4 if self.fast_mock else 12

        # Stage 1: Bitstream & DDR4 MIG check
        t0 = time.monotonic()
        cb(0, "active", 0.35, 0.0, 0.0, 0.0, 0.0, "Checking SLLM hardware version & PL DDR4 MIG calibration...")
        time.sleep(step_sleep * 2)
        cb(
            0,
            "done",
            1.0,
            0.0,
            0.0,
            0.0,
            time.monotonic() - t0,
            "SLLM · CAPS 0x02080B16 · MIG Calib OK (MOCK)",
        )

        # Stage 2: PS DDR4 2 MiB Hugepages + DCache clean
        t0 = time.monotonic()
        ps_mb = model.ps_bytes / (1024 * 1024)
        for i in range(1, n_ticks + 1):
            frac = i / n_ticks
            done = ps_mb * frac
            rate = 1480.0 + (i % 3) * 42.0
            detail = f"{model.ps_pages} × 2 MiB hugepages · {'DCache clean PoC' if i == n_ticks else 'populating PS DDR4'}"
            cb(1, "active" if i < n_ticks else "done", frac, done, ps_mb, rate, time.monotonic() - t0, detail)
            time.sleep(step_sleep)

        # Stage 3: PL DDR4 4 GiB streaming transfer
        t0 = time.monotonic()
        pl_mb = model.pl_bytes / (1024 * 1024)
        for i in range(1, n_ticks + 1):
            frac = i / n_ticks
            done = pl_mb * frac
            rate = 920.0 + (i % 4) * 35.0
            detail = "64 MiB chunks via 0x5_0000_0000 + readback verify"
            cb(2, "active" if i < n_ticks else "done", frac, done, pl_mb, rate, time.monotonic() - t0, detail)
            time.sleep(step_sleep)

        # Stage 4: Plan & RoPE lowering + Tokenizer
        t0 = time.monotonic()
        cb(3, "active", 0.3, 0.0, 0.0, 0.0, 0.0, "Lowering SLLMPLAN 1 descriptors (ARGMAX + TOPK64)...")
        self.tokenizer = HfBpeTokenizer(model.tokenizer_path, vocab_size=model.vocab_size)
        time.sleep(step_sleep * 2)
        est_descs = model.num_layers * 52 + 80
        kv_base = ((model.pl_bytes + PAGE_BYTES - 1) // PAGE_BYTES) * PAGE_BYTES
        embed_in_pl = (kv_base + model.vocab_size * model.d_model * 2) <= (4 << 30)
        cb(
            3,
            "done",
            1.0,
            0.0,
            0.0,
            0.0,
            time.monotonic() - t0,
            f"{est_descs} descs · KV 0x{kv_base:08x} · tok={self.tokenizer.backend_name}",
        )

        # Stage 5: Active & Ready
        tot_s = time.monotonic() - t_all
        self.active_model = model
        self.ctx_cap = min(mode.ctx_cap, model.default_ctx)
        self.pos = 0
        info = LoadedInfo(
            version_hex=SLLM_MAGIC,
            caps_hex=0x0208_0B16,
            clock_mhz=self.clock_mhz,
            num_descs=est_descs,
            num_segments=1 if est_descs <= 2046 else 2,
            kv_base=kv_base,
            embed_in_pl=embed_in_pl,
            total_load_s=tot_s,
            tokenizer_backend=self.tokenizer.backend_name,
        )
        self.loaded_info = info
        cb(4, "done", 1.0, 0.0, 0.0, 0.0, tot_s, f"Ready in {tot_s:.2f}s (SIMULATED MOCK)")
        return info

    def apply_mode(self, mode: ModeConfig) -> None:
        pass

    def prepare_mock_reply(self, prompt_text: str) -> None:
        low = prompt_text.lower()
        if "gutenberg" in low or "printing" in low:
            reply = self._DEMO_REPLIES[0]
        elif "ddr4" in low or "bandwidth" in low or "fpga" in low:
            reply = self._DEMO_REPLIES[1]
        elif "python" in low or "moving average" in low or "code" in low:
            reply = self._DEMO_REPLIES[2]
        else:
            reply = self._DEMO_REPLIES[self._reply_idx % len(self._DEMO_REPLIES)]
            self._reply_idx += 1
        self._stream_ids = self.tokenizer.encode(reply, add_bos=False)
        if not self._stream_ids:
            self._stream_ids = [42, 43, 44]
        self._stream_cursor = 0

    def step(self, token_id: int, mode: ModeConfig, is_prefill: bool = False) -> TokenTelemetry:
        assert self.active_model is not None
        m = self.active_model
        _, blabel, _, _, _, bw_scale = mode.burst
        # Honest footprint-derived simulation: effective BW ~ 35.0 GB/s * bw_scale (when balanced)
        ps_b = m.ps_bytes
        pl_b = m.pl_bytes + (self.pos + 1) * m.num_layers * m.num_kv_heads * (64 + 2 * m.head_dim)
        # Dual-channel bottleneck is max(PS / 18.2 GB/s, PL / 18.0 GB/s)
        ps_peak = 18.2 * bw_scale
        pl_peak = 18.0 * (bw_scale if mode.burst[3] < 63 else 1.0)
        jitter = 1.0 + self.rng.uniform(-0.015, 0.015)
        fabric_s = max(ps_b / (ps_peak * 1e9), pl_b / (pl_peak * 1e9)) * jitter
        # Tiny models shouldn't divide by near-zero
        fabric_s = max(fabric_s, 0.008)
        cycles = int(round(fabric_s * self.clock_mhz * 1e6))
        fabric_ms = cycles / (self.clock_mhz * 1e3)
        embed_ms = 0.12 if (self.loaded_info and self.loaded_info.embed_in_pl) else 4.20
        host_ms = 0.35 + (0.18 if mode.decode_mode == "sampling" else 0.0)
        wall_ms = fabric_ms + embed_ms + host_ms

        # Sleep a tiny real interval so live streaming + sparkline look smooth in preview & fast in PTY test
        delay = 0.005 if self.fast_mock else min(0.065, max(0.025, fabric_ms / 1800.0))
        time.sleep(delay)

        if is_prefill:
            next_tok = self._stream_ids[0] if self._stream_ids else 10
        else:
            if self._stream_cursor < len(self._stream_ids):
                next_tok = self._stream_ids[self._stream_cursor]
                self._stream_cursor += 1
            else:
                # Signal natural stop with EOS if known
                next_tok = next(iter(self.tokenizer.eos_ids), 2)

        logit = 12.4 + self.rng.uniform(-1.5, 2.5)
        cur_pos = self.pos
        self.pos = min(self.ctx_cap - 1, self.pos + 1)
        return TokenTelemetry(
            pos=cur_pos,
            ctx_cap=self.ctx_cap,
            token_id=next_tok,
            logit=logit,
            cycles=cycles,
            fabric_ms=fabric_ms,
            wall_ms=wall_ms,
            embed_ms=embed_ms,
            host_ms=host_ms,
            ps_bytes=ps_b,
            pl_bytes=pl_b,
            ps_stall_pct=max(0.1, (1.0 - bw_scale) * 18.0 + self.rng.uniform(0.2, 0.9)),
            pl_stall_pct=max(0.1, (1.0 - (bw_scale if mode.burst[3] < 63 else 1.0)) * 15.0 + self.rng.uniform(0.1, 0.6)),
            decode_mode=mode.decode_label,
            burst_label=blabel,
            is_prefill=is_prefill,
        )


class LiveSllmBackend(BaseSllmBackend):
    """
    Real AMD RFSoC 4x2 hardware backend driving `sllm_rfsoc4x2.bit` via `sllm_driver.py` primitives.
    Streams exact chunked load progress, writes live AXI burst CSRs, supports both hardware
    `GEMV_OP_ARGMAX` and `GEMV_OP_TOPK64`, and reads exact hardware telemetry registers per token.
    """

    is_mock = False

    def __init__(
        self,
        bitstream: Path,
        workdir: Path,
        driver_dir: Optional[Path] = None,
        clock_mhz: float = 300.0,
        reload_bitstream: bool = False,
        remote_url: Optional[str] = None,
    ) -> None:
        super().__init__(clock_mhz)
        self.bitstream = bitstream
        self.workdir = workdir
        self.driver_dir = driver_dir
        self.reload_bitstream = reload_bitstream
        self.remote_url = remote_url.rstrip("/") if remote_url else None
        self._drv = None  # imported sllm_driver module
        self._ol = None
        self._mmio = None
        self._ps_va: Optional[int] = None
        self._ps_size: int = 0
        self._ps_libc = None
        self._nr_orig: Optional[int] = None
        self._ps_phys: List[int] = []
        self._gm_buf = None
        self._emb_mm = None
        self.header: List[int] = []
        self.ops: List[list] = []
        self.embed = None
        self.rope = None
        self.ple = None
        self._lw_argmax = None
        self._lw_topk64 = None
        self._resident_mode: Optional[str] = None
        self._btt_log2: int = 14

    def _import_driver(self):
        if self._drv is not None:
            return self._drv
        search = []
        if self.driver_dir:
            search.append(self.driver_dir)
        here = Path(__file__).resolve().parent
        search.extend([here, here.parent / "deploy"])
        for p in search:
            if p.exists() and (p / "sllm_driver.py").exists():
                sp = str(p)
                if sp not in sys.path:
                    sys.path.insert(0, sp)
                break
        import sllm_driver as drv  # type: ignore

        self._drv = drv
        return drv

    def _ps_addr(self, off: int) -> int:
        return self._ps_phys[off // PAGE_BYTES] + off % PAGE_BYTES

    def _unload_buffers(self) -> None:
        if self._emb_mm is not None:
            try:
                self._emb_mm.close()
            except Exception:
                pass
            self._emb_mm = None
        self.embed = None
        self.rope = None
        self.ple = None
        if self._gm_buf is not None:
            try:
                self._gm_buf.freebuffer()
            except Exception:
                pass
            self._gm_buf = None
        if self._ps_va is not None and self._ps_libc is not None:
            try:
                self._ps_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                self._ps_libc.munmap(self._ps_va, self._ps_size)
            except Exception:
                pass
            self._ps_va = None
            self._ps_size = 0
        if self._nr_orig is not None:
            try:
                Path("/proc/sys/vm/nr_hugepages").write_text(str(self._nr_orig))
            except Exception:
                pass
            self._nr_orig = None
        self._ps_phys = []
        self._lw_argmax = None
        self._lw_topk64 = None
        self._resident_mode = None

    def _open_pkg_stream(self, pkg: Path, name: str):
        p = pkg / name
        if p.exists():
            return p.open("rb")
        if self.remote_url:
            import urllib.request

            return urllib.request.urlopen(f"{self.remote_url}/{pkg.name}/{name}", timeout=30.0)
        raise FileNotFoundError(f"Missing {p} (pass --remote-url to stream weights over HTTP)")

    def _load_ps_hugepages(self, pkg: Path, n: int, cb: ProgressFn) -> None:
        t0 = time.monotonic()
        pages = (n + PAGE_BYTES - 1) // PAGE_BYTES
        nr_path = Path("/proc/sys/vm/nr_hugepages")
        self._nr_orig = int(nr_path.read_text())
        Path("/proc/sys/vm/drop_caches").write_text("3")
        Path("/proc/sys/vm/compact_memory").write_text("1")
        nr_path.write_text(str(self._nr_orig + pages))

        got = int(nr_path.read_text()) - self._nr_orig
        assert got >= pages, f"only {got} of {pages} 2 MiB hugepages available"
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        size = pages * PAGE_BYTES
        va = libc.mmap(None, size, 3, 0x02 | 0x20 | 0x8000 | 0x40000, -1, 0)
        assert va not in (None, ctypes.c_void_p(-1).value), f"hugepage mmap failed (errno {ctypes.get_errno()})"
        self._ps_libc, self._ps_va, self._ps_size = libc, va, size

        chunk_sz = 16 << 20
        total_mb = n / (1024 * 1024)
        done = 0
        with self._open_pkg_stream(pkg, "ps_weights.bin") as f:
            while done < n:
                want = min(chunk_sz, n - done)
                data = f.read(want)
                assert data, f"short read on {pkg.name}/ps_weights.bin"
                got_b = len(data)
                ctypes.memmove(va + done, data, got_b)
                done += got_b
                el = max(time.monotonic() - t0, 1e-4)
                cb(1, "active", 0.90 * (done / max(n, 1)), done / (1024 * 1024), total_mb, (done / (1024 * 1024)) / el, el, f"{pages} × 2 MiB hugepages")

        # Clean ARM DCache to PoC for non-coherent HP0..HP3 DMA ports
        drv = self._import_driver()
        so = self.workdir.resolve() / "libdcache.so"
        if not so.exists():
            src = Path(drv.__file__).with_name("dcache_clean.c")
            subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", str(so), str(src)], check=True)
        cb(1, "active", 0.95, total_mb, total_mb, total_mb / max(time.monotonic() - t0, 1e-4), time.monotonic() - t0, "Cleaning ARM DCache to PoC...")
        ctypes.CDLL(str(so)).dcache_clean_poc(ctypes.c_void_p(va), ctypes.c_size_t(size))

        phys: List[int] = []
        with open("/proc/self/pagemap", "rb") as pm:
            for p in range(pages):
                pm.seek(((va + p * PAGE_BYTES) >> 12) * 8)
                e = struct.unpack("<Q", pm.read(8))[0]
                assert e >> 63, "huge page not present"
                phys.append((e & ((1 << 55) - 1)) << 12)
        assert all(ph % PAGE_BYTES == 0 for ph in phys)
        self._ps_phys = phys
        el = max(time.monotonic() - t0, 1e-4)
        cb(1, "done", 1.0, total_mb, total_mb, total_mb / el, el, f"{pages} × 2 MiB pages · DCache cleaned")

    def _load_pl_stream(self, pkg: Path, name: str, n: int, base: int, cb: Optional[ProgressFn], t0: float, stage_total: int, stage_off: int) -> None:
        import numpy as np  # type: ignore

        drv = self._import_driver()
        fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        step = 64 << 20
        try:
            with self._open_pkg_stream(pkg, name) as f:
                for off in range(0, n, step):
                    want = min(step, n - off)
                    parts = []
                    rem = want
                    while rem > 0:
                        b = f.read(rem)
                        assert b, f"short PL stream {pkg.name}/{name}"
                        parts.append(b)
                        rem -= len(b)
                    raw = parts[0] if len(parts) == 1 else b"".join(parts)
                    chunk = np.frombuffer(raw, dtype=np.uint8)
                    pad = (-chunk.size) % 8
                    chunk = np.concatenate([chunk, np.zeros(pad, np.uint8)]) if pad else chunk
                    mm = mmap.mmap(
                        fd,
                        chunk.size,
                        mmap.MAP_SHARED,
                        mmap.PROT_READ | mmap.PROT_WRITE,
                        offset=drv.PL_HOST_WINDOW + base + off,
                    )
                    np.frombuffer(mm, dtype=np.uint64)[:] = chunk.view(np.uint64)
                    back = np.frombuffer(mm, dtype=np.uint64)[::4096]
                    assert np.array_equal(back, chunk.view(np.uint64)[::4096]), f"PL readback mismatch at {off:#x}"
                    del back
                    mm.close()
                    if cb is not None:
                        done_tot = stage_off + off + want
                        el = max(time.monotonic() - t0, 1e-4)
                        done_mb = done_tot / (1024 * 1024)
                        tot_mb = stage_total / (1024 * 1024)
                        cb(2, "active", min(0.99, done_tot / max(stage_total, 1)), done_mb, tot_mb, done_mb / el, el, f"0x{base + off:08x} verified")
        finally:
            os.close(fd)

    def _make_topk64_lowered(self, lw_argmax):
        """Derive hardware `GEMV_OP_TOPK64` descriptor schedule directly from lowered ARGMAX schedule."""
        drv = self._import_driver()
        descs = lw_argmax.descs.copy()
        for i in range(len(descs)):
            if (int(descs[i, 0]) & 0xF) == drv.OP_GEMV_RUN and (int(descs[i, 1]) & 0x7) == drv.GEMV_OP_ARGMAX:
                descs[i, 1] = (int(descs[i, 1]) & ~0x7) | drv.GEMV_OP_TOPK64
        # Final descriptor is copy_uram_to_io(ARG_BANK, ARG_BASE, 0, 1) -> copy 64 merged TopK beats
        assert (int(descs[-1, 0]) & 0xF) == drv.OP_COPY_IO, "Expected final result copy descriptor"
        descs[-1, 2] = 64
        return drv.Lowered(descs, list(lw_argmax.segments), list(lw_argmax.op_of))

    def _write_axi_cfg(self, mode: ModeConfig) -> None:
        if self._mmio is None:
            return
        drv = self._import_driver()
        _, _, ps_arlen, pl_arlen, max_out, _ = mode.burst
        self._mmio.write(drv.REG_PS_CFG, (self._btt_log2 & 0x1F) | ((ps_arlen & 0xFF) << 8) | ((max_out & 0x1F) << 16))
        self._mmio.write(drv.REG_PL_CFG, (pl_arlen & 0xFF) | ((max_out & 0x1F) << 8))

    def load_model(self, model: ModelEntry, mode: ModeConfig, cb: ProgressFn) -> LoadedInfo:
        import asyncio
        import numpy as np  # type: ignore

        try:
            asyncio.get_event_loop()
        except RuntimeError:
            asyncio.set_event_loop(asyncio.new_event_loop())

        from pynq import MMIO, Overlay, allocate  # type: ignore

        assert model.pkg_dir is not None, "Live hardware mode requires an on-disk converted package"
        pkg = model.pkg_dir
        drv = self._import_driver()
        t_all = time.monotonic()

        self._unload_buffers()
        self.header, ops = drv.read_plan(pkg)
        d, vocab, self._btt_log2 = self.header[0], self.header[5], self.header[7]
        ctx_cap = min(mode.ctx_cap, self.header[8])

        # Stage 1: Bitstream & DDR4 MIG Calibration
        t0 = time.monotonic()
        cb(0, "active", 0.25, 0.0, 0.0, 0.0, 0.0, f"Configuring {self.bitstream.name}...")
        if self._ol is None or self.reload_bitstream:
            self._ol = Overlay(str(self.bitstream))
            self._mmio = MMIO(0xA000_0000, 0x20000)
        assert self._mmio is not None
        ver = int(self._mmio.read(drv.REG_VERSION))
        assert ver in getattr(drv, "SLLM_MAGICS", (drv.SLLM_MAGIC,)), f"Unexpected REG_VERSION=0x{ver:08x}"
        t_cal = time.monotonic()
        while not (self._mmio.read(drv.REG_STATUS) & (1 << 4)):
            assert time.monotonic() - t_cal < 5.0, "PL DDR4 MIG calibration incomplete"
            time.sleep(0.01)
        caps = int(self._mmio.read(drv.REG_CAPS))
        self._write_axi_cfg(mode)
        cb(0, "done", 1.0, 0.0, 0.0, 0.0, time.monotonic() - t0, f"SLLM · CAPS 0x{caps:08x} · MIG Calib OK")

        # Stage 2: PS DDR4 2 MiB Hugepages + DCache Clean + Gammas CMA
        try:
            mf_files = json.loads((pkg / "manifest.json").read_text())["files"]
            ps_n = int(mf_files["ps_weights.bin"]["bytes"])
            self._load_ps_hugepages(pkg, ps_n, cb)
            gm = np.fromfile(pkg / "gammas.bin", dtype=np.uint8)
            self._gm_buf = allocate(shape=(gm.size,), dtype=np.uint8)
            self._gm_buf[:] = gm
            self._gm_buf.flush()

            # Stage 3: PL DDR4 4 GiB Streaming Transfer (+ optional embed placement)
            t0 = time.monotonic()
            pl_n = int(mf_files["pl_weights.bin"]["bytes"])
            kv_base = (pl_n + PAGE_BYTES - 1) // PAGE_BYTES * PAGE_BYTES
            if hasattr(drv, "kv_layout"):
                _, kv_bytes = drv.kv_layout(ops, ctx_cap)
            else:
                kv_bytes = self.header[2] * self.header[3] * ctx_cap * drv.KV_STRIDE
            assert kv_base + kv_bytes <= 4 << 30, "PL DDR4 overflow for weights + KV cache"

            emb_n = vocab * d * 2
            emb_base = -(-(kv_base + kv_bytes) // PAGE_BYTES) * PAGE_BYTES
            embed_in_pl = (emb_base + emb_n) <= (4 << 30)
            stage_total = pl_n + (emb_n if embed_in_pl else 0)

            self._load_pl_stream(pkg, "pl_weights.bin", pl_n, 0, cb, t0, stage_total, 0)
            if embed_in_pl:
                self._load_pl_stream(pkg, "embed.bin", emb_n, emb_base, cb, t0, stage_total, pl_n)
                fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
                self._emb_mm = mmap.mmap(fd, emb_n, mmap.MAP_SHARED, mmap.PROT_READ, offset=drv.PL_HOST_WINDOW + emb_base)
                os.close(fd)
                self.embed = np.frombuffer(self._emb_mm, dtype="<u2").reshape(vocab, d)
            else:
                self.embed = np.memmap(pkg / "embed.bin", dtype="<u2", mode="r").reshape(vocab, d)
            el = max(time.monotonic() - t0, 1e-4)
            tot_mb = stage_total / (1024 * 1024)
            cb(2, "done", 1.0, tot_mb, tot_mb, tot_mb / el, el, f"Embed in {'PL DDR4' if embed_in_pl else 'mmap storage'}")

            # Stage 4: Plan & RoPE Lowering + Tokenizer
            t0 = time.monotonic()
            cb(3, "active", 0.3, 0.0, 0.0, 0.0, 0.0, "Lowering ARGMAX + TOPK64 descriptors...")
            am = drv.AddrMap(self._ps_addr, 0, int(self._gm_buf.physical_address), kv_base, ctx_cap)
            self._lw_argmax = drv.lower_plan(self.header, ops, am, caps, False)
            self._lw_topk64 = self._make_topk64_lowered(self._lw_argmax)
            self.ops = ops
            if hasattr(drv, "header_extra"):
                _, rot_s, rot_g, d_ple, _ = drv.header_extra(self.header)
                self.rope = np.fromfile(pkg / "rope.bin", dtype="<i2").reshape(-1, 2 * (rot_s + rot_g))
                if d_ple > 0:
                    if (pkg / "ple_embed.bin").exists():
                        self.ple = np.memmap(pkg / "ple_embed.bin", dtype="<u2", mode="r").reshape(vocab, self.header[2] * d_ple)
                    elif self.remote_url and hasattr(drv, "HttpRangeRowTable"):
                        self.ple = drv.HttpRangeRowTable(f"{self.remote_url}/{pkg.name}/ple_embed.bin", self.header[2] * d_ple)
                    else:
                        raise FileNotFoundError(f"Missing {pkg / 'ple_embed.bin'} (pass --remote-url)")
                else:
                    self.ple = None
            else:
                self.rope = np.fromfile(pkg / "rope.bin", dtype="<i2").reshape(-1, 128)
                self.ple = None
            cb(3, "active", 0.7, 0.0, 0.0, 0.0, time.monotonic() - t0, "Loading tokenizer.json...")
            self.tokenizer = HfBpeTokenizer(model.tokenizer_path, vocab_size=model.vocab_size)
            cb(
                3,
                "done",
                1.0,
                0.0,
                0.0,
                0.0,
                time.monotonic() - t0,
                f"{len(self._lw_argmax.descs)} descs · {len(self._lw_argmax.segments)} seg · KV 0x{kv_base:08x}",
            )

            # Stage 5: Active & Ready
            tot_s = time.monotonic() - t_all
            self.active_model = model
            self.ctx_cap = ctx_cap
            self.pos = 0
            self._resident_mode = None
            info = LoadedInfo(
                version_hex=ver,
                caps_hex=caps,
                clock_mhz=self.clock_mhz,
                num_descs=len(self._lw_argmax.descs),
                num_segments=len(self._lw_argmax.segments),
                kv_base=kv_base,
                embed_in_pl=embed_in_pl,
                total_load_s=tot_s,
                tokenizer_backend=self.tokenizer.backend_name,
            )
            self.loaded_info = info
            cb(4, "done", 1.0, 0.0, 0.0, 0.0, tot_s, f"Ready in {tot_s:.2f}s · HW LIVE")
            return info
        except BaseException:
            self._unload_buffers()
            raise

    def apply_mode(self, mode: ModeConfig) -> None:
        self._write_axi_cfg(mode)

    def _run_segment(self, lw, start: int, end: int, load: bool = True, timeout_s: float = 10.0) -> Tuple[int, int, int, int, int]:
        drv = self._import_driver()
        a = self._mmio.array
        if load:
            a[drv.DESC_BRAM_BASE // 4 : drv.DESC_BRAM_BASE // 4 + (end - start) * 8] = lw.descs[start:end].ravel()
        self._mmio.write(drv.REG_DESC_COUNT, end - start)
        self._mmio.write(drv.REG_CTRL, 0xA)
        self._mmio.write(drv.REG_CTRL, 1)
        t0 = time.monotonic()
        while True:
            st = int(self._mmio.read(drv.REG_STATUS))
            if not (st & 1) and (st & 2):
                break
            if time.monotonic() - t0 > timeout_s:
                raise TimeoutError(f"STATUS=0x{st:08x} DBG=0x{self._mmio.read(drv.REG_FSM_PC_DBG):08x}")
        assert not (st & 0xC), f"AXI error STATUS=0x{st:08x}"
        cyc = int(self._mmio.read(drv.REG_CYCLES_LO)) | (int(self._mmio.read(drv.REG_CYCLES_HI)) << 32)
        ps_r = int(self._mmio.read(drv.REG_PS_R_CNT))
        pl_r = int(self._mmio.read(drv.REG_PL_R_CNT))
        ps_st = int(self._mmio.read(drv.REG_PS_STALL_CNT))
        pl_st = int(self._mmio.read(drv.REG_PL_STALL_CNT))
        return cyc, ps_r, pl_r, ps_st, pl_st

    def step(self, token_id: int, mode: ModeConfig, is_prefill: bool = False) -> TokenTelemetry:
        import numpy as np  # type: ignore

        drv = self._import_driver()
        assert self.pos < self.ctx_cap, f"KV context full ({self.pos}/{self.ctx_cap}); press [R] to reset"
        use_topk = (mode.decode_mode == "sampling") and not is_prefill
        lw = self._lw_topk64 if use_topk else self._lw_argmax
        cur_mode_key = "topk64" if use_topk else "argmax"

        t_wall0 = time.monotonic()
        if self.ple is not None:
            io = drv.io_words(self.header, self.embed, self.rope, token_id, self.pos, self.ple)
        else:
            io = drv.io_words(self.header, self.embed, self.rope, token_id, self.pos)
        t_emb1 = time.monotonic()

        a = self._mmio.array
        a[drv.IO_BRAM_BASE // 4 : drv.IO_BRAM_BASE // 4 + io.size * 2] = io.view(np.uint32)
        self._mmio.write(drv.REG_POS, self.pos)

        tot_cyc = tot_ps_r = tot_pl_r = tot_ps_st = tot_pl_st = 0
        if len(lw.segments) == 1 and self._resident_mode == cur_mode_key:
            c, psr, plr, psst, plst = self._run_segment(lw, 0, len(lw.descs), load=False)
            tot_cyc, tot_ps_r, tot_pl_r, tot_ps_st, tot_pl_st = c, psr, plr, psst, plst
        else:
            for s, e in lw.segments:
                c, psr, plr, psst, plst = self._run_segment(lw, s, e, load=True)
                tot_cyc += c
                tot_ps_r += psr
                tot_pl_r += plr
                tot_ps_st += psst
                tot_pl_st += plst
            self._resident_mode = cur_mode_key if len(lw.segments) == 1 else None

        t_run1 = time.monotonic()
        base = drv.IO_BRAM_BASE // 4
        if use_topk:
            pairs: List[Tuple[int, float]] = []
            for i in range(64):
                tid = int(a[base + 2 * i])
                if tid >= 0x8000_0000:
                    tid -= 0x1_0000_0000
                bits = int(a[base + 2 * i + 1]) & 0xFFFF_FFFF
                lg = struct.unpack("<f", struct.pack("<I", bits))[0]
                pairs.append((tid, lg))
            next_tok, logit = sample_topk_logits(pairs, mode.temperature, mode.top_k, self.rng)
        else:
            next_tok = int(a[base])
            bits = int(a[base + 1]) & 0xFFFF_FFFF
            logit = struct.unpack("<f", struct.pack("<I", bits))[0]

        t_end = time.monotonic()
        cur_pos = self.pos
        self.pos += 1
        fabric_ms = tot_cyc / (self.clock_mhz * 1e3)
        return TokenTelemetry(
            pos=cur_pos,
            ctx_cap=self.ctx_cap,
            token_id=next_tok,
            logit=logit,
            cycles=tot_cyc,
            fabric_ms=fabric_ms,
            wall_ms=(t_end - t_wall0) * 1e3,
            embed_ms=(t_emb1 - t_wall0) * 1e3,
            host_ms=(t_end - t_run1) * 1e3,
            ps_bytes=tot_ps_r * 16,  # 4x128b HP beats = 16 B/beat
            pl_bytes=tot_pl_r * 64,  # 512b MIG beats = 64 B/beat
            ps_stall_pct=min(100.0, 100.0 * tot_ps_st / max(4 * tot_cyc, 1)),
            pl_stall_pct=min(100.0, 100.0 * tot_pl_st / max(tot_cyc, 1)),
            decode_mode=mode.decode_label,
            burst_label=mode.burst[1],
            is_prefill=is_prefill,
        )

    def close(self) -> None:
        self._unload_buffers()
        super().close()


# ---------------------------------------------------------------------------
# Transcript Entry & Main TUI Application
# ---------------------------------------------------------------------------


@dataclass
class Turn:
    role: str  # "user" | "assistant" | "system" | "bench"
    text: str
    meta: str = ""


class SllmTui:
    def __init__(
        self,
        backend: BaseSllmBackend,
        models: List[ModelEntry],
        mode: ModeConfig,
        truecolor: bool = True,
        initial_model: Optional[str] = None,
    ) -> None:
        self.backend = backend
        self.models = models
        self.mode = mode
        self.th = Theme(truecolor=truecolor)

        self.view = "models"  # "models" | "loading" | "console"
        self.show_mode_modal = False
        self.mode_cursor = 0
        self.model_cursor = 0
        self.input_focused = False
        self.input_buf = ""
        self.input_cursor = 0
        self.preset_idx = -1
        self.scroll_offset = 0

        self.turns: List[Turn] = []
        self.tok_history: List[float] = []
        self.last_telem: Optional[TokenTelemetry] = None
        self.status_msg = "Select a model with ↑/↓ and press Enter to load onto RFSoC 4x2."
        self.error_msg = ""

        self.stages: List[LoadStage] = self._fresh_stages()
        self.loading_model: Optional[ModelEntry] = None
        self.load_started_at: float = 0.0
        self.load_done_at: float = 0.0

        self.generating = False
        self.cancel_ev = threading.Event()
        self.ev_q: "queue.Queue[Tuple[str, object]]" = queue.Queue()
        self.running = True
        self.resized = True
        self.spin_idx = 0
        self.rows, self.cols = self._term_size()
        self._orig_termios = None
        self._in_alt = False

        if initial_model:
            for i, m in enumerate(self.models):
                if initial_model.lower() in (m.model_id.lower(), m.card_title.lower()):
                    self.model_cursor = i
                    self._start_load(m)
                    break

    @staticmethod
    def _fresh_stages() -> List[LoadStage]:
        return [
            LoadStage(0, "1. Bitstream & DDR4 MIG Calibration"),
            LoadStage(1, "2. PS DDR4 2 MiB Hugepages + DCache Clean"),
            LoadStage(2, "3. PL DDR4 4 GiB Streaming Transfer"),
            LoadStage(3, "4. Plan & RoPE Descriptor Lowering"),
            LoadStage(4, "5. Active & Ready"),
        ]

    @staticmethod
    def _term_size() -> Tuple[int, int]:
        try:
            packed = fcntl.ioctl(sys.stdout.fileno(), termios.TIOCGWINSZ, b"\x00" * 8)
            r, c, _, _ = struct.unpack("HHHH", packed)
            if r > 0 and c > 0:
                return max(20, r), max(60, c)
        except Exception:
            pass
        sz = os.get_terminal_size(fallback=(128, 38)) if sys.stdout.isatty() else os.terminal_size((128, 38))
        return max(20, sz.lines), max(60, sz.columns)

    def _enter_terminal(self) -> None:
        fd = sys.stdin.fileno()
        if os.isatty(fd):
            self._orig_termios = termios.tcgetattr(fd)
            tty.setraw(fd)
        sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")
        sys.stdout.flush()
        self._in_alt = True

    def _restore_terminal(self) -> None:
        if self._in_alt:
            try:
                sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
                sys.stdout.flush()
            except Exception:
                pass
            self._in_alt = False
        if self._orig_termios is not None:
            try:
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSANOW, self._orig_termios)
            except Exception:
                pass
            self._orig_termios = None

    # ---- Background Model Loader ----

    def _start_load(self, model: ModelEntry) -> None:
        if self.generating:
            self.cancel_ev.set()
        self.loading_model = model
        self.stages = self._fresh_stages()
        self.error_msg = ""
        self.load_started_at = time.monotonic()
        self.load_done_at = 0.0
        self.view = "loading"
        self.show_mode_modal = False

        def _cb(idx: int, status: str, prog: float, done_mb: float, tot_mb: float, rate: float, el: float, detail: str) -> None:
            self.ev_q.put(("load_stage", (idx, status, prog, done_mb, tot_mb, rate, el, detail)))

        def _worker() -> None:
            try:
                info = self.backend.load_model(model, self.mode, _cb)
                self.ev_q.put(("load_ok", (model, info)))
            except BaseException as exc:
                self.ev_q.put(("load_err", str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    # ---- Background Token Generator / Bench 32:32 ----

    def _start_generate(self, prompt_text: str, force_bench: bool = False) -> None:
        if self.generating or self.backend.active_model is None:
            return
        model = self.backend.active_model
        pmode = "bench32" if force_bench else self.mode.prompt_mode
        self.generating = True
        self.cancel_ev.clear()
        self.input_focused = False
        self.scroll_offset = 0
        self.error_msg = ""

        if pmode == "bench32":
            self.backend.reset_kv()
            self.turns.append(Turn("bench", "Benchmark 32:32 — 32-token prefill + 32-token decode", self.mode.burst[1]))
            self.turns.append(Turn("assistant", "", "running..."))
        else:
            self.turns.append(Turn("user", prompt_text, pmode.upper()))
            self.turns.append(Turn("assistant", "", "prefilling..."))

        if isinstance(self.backend, MockSllmBackend):
            self.backend.prepare_mock_reply(prompt_text)

        turn_idx = len(self.turns) - 1
        mode_snap = ModeConfig(**self.mode.__dict__)

        def _worker() -> None:
            try:
                tok = self.backend.tokenizer
                if pmode == "bench32":
                    base_txt = CURATED_PROMPTS[0][2]
                    prompt_ids = tok.encode(base_txt, add_bos=True)
                    while len(prompt_ids) < 32:
                        prompt_ids.extend(prompt_ids or [10, 11, 12])
                    prompt_ids = prompt_ids[:32]
                    max_new = 32
                else:
                    prompt_ids = format_prompt_for_model(
                        model.family_raw, pmode, prompt_text, is_first_turn=(self.backend.pos == 0), tok=tok
                    )
                    if not prompt_ids:
                        prompt_ids = [tok.bos_id or 1]
                    max_new = mode_snap.max_new_tokens

                # Keep room in KV cache
                avail = self.backend.ctx_cap - self.backend.pos - 2
                if avail <= 0:
                    self.ev_q.put(("gen_err", (turn_idx, "KV cache full — press [R] to reset.")))
                    return
                if len(prompt_ids) > avail:
                    prompt_ids = prompt_ids[-avail:]

                # Prefill prompt tokens (pos .. pos + len - 1)
                t_pre0 = time.monotonic()
                last_t: Optional[TokenTelemetry] = None
                for i, tid in enumerate(prompt_ids):
                    if self.cancel_ev.is_set():
                        self.ev_q.put(("gen_done", (turn_idx, "cancelled during prefill")))
                        return
                    is_last_prompt = i == len(prompt_ids) - 1
                    last_t = self.backend.step(tid, mode_snap, is_prefill=not is_last_prompt)
                    self.ev_q.put(("prefill_tick", (turn_idx, i + 1, len(prompt_ids), last_t)))
                pre_ms = (time.monotonic() - t_pre0) * 1e3

                # Autoregressive decode loop
                gen_ids: List[int] = []
                prev_text = ""
                fab_ms_sum = 0.0
                wall_ms_sum = 0.0
                bw_sum = 0.0
                assert last_t is not None
                cur_tok = last_t.token_id

                for step_i in range(max_new):
                    if self.cancel_ev.is_set():
                        break
                    if cur_tok in tok.eos_ids and pmode != "bench32":
                        break
                    gen_ids.append(cur_tok)
                    delta, prev_text = tok.decode_delta(gen_ids, prev_text)
                    fab_ms_sum += last_t.fabric_ms
                    wall_ms_sum += last_t.wall_ms
                    bw_sum += last_t.eff_bw_gbs
                    self.ev_q.put(("gen_tok", (turn_idx, prev_text, last_t)))
                    if step_i + 1 >= max_new or self.backend.pos >= self.backend.ctx_cap - 1:
                        break
                    # Pick up live burst/decode mode changes between tokens!
                    live_mode = ModeConfig(**self.mode.__dict__)
                    last_t = self.backend.step(cur_tok, live_mode, is_prefill=False)
                    cur_tok = last_t.token_id

                n_gen = max(1, len(gen_ids))
                avg_fab = 1000.0 / max(fab_ms_sum / n_gen, 1e-6)
                avg_wall = 1000.0 / max(wall_ms_sum / n_gen, 1e-6)
                avg_bw = bw_sum / n_gen
                suffix = " · CANCELLED" if self.cancel_ev.is_set() else ""
                summary = (
                    f"{len(prompt_ids)} prompt ({pre_ms:.0f} ms) → {len(gen_ids)} gen · "
                    f"{avg_fab:.2f} tok/s fabric · {avg_wall:.2f} tok/s wall · {avg_bw:.1f} GB/s{suffix}"
                )
                self.ev_q.put(("gen_done", (turn_idx, summary)))
            except BaseException as exc:
                self.ev_q.put(("gen_err", (turn_idx, str(exc))))

        threading.Thread(target=_worker, daemon=True).start()

    # ---- Event Queue Processing ----

    def _drain_events(self) -> bool:
        dirty = False
        while True:
            try:
                kind, payload = self.ev_q.get_nowait()
            except queue.Empty:
                break
            dirty = True
            if kind == "load_stage":
                idx, status, prog, done_mb, tot_mb, rate, el, detail = payload  # type: ignore
                st = self.stages[idx]
                st.status = status
                st.progress = prog
                st.done_mb = done_mb
                st.total_mb = tot_mb
                st.rate_mbs = rate
                st.elapsed_s = el
                st.detail = detail
            elif kind == "load_ok":
                model, info = payload  # type: ignore
                self.load_done_at = time.monotonic()
                self.turns = [
                    Turn(
                        "system",
                        f"Loaded {model.card_title} ({model.num_layers}L · d={model.d_model} · GQA {model.gqa_str} · "
                        f"PS {model.ps_bytes/1e9:.2f} GB + PL {model.pl_bytes/1e9:.2f} GB) in {info.total_load_s:.2f}s. "
                        f"Press [Tab] for a curated prompt, [I] to type, [S] for Mode Switcher, or [M] to switch models.",
                        f"SLLM · {info.num_descs} descs",
                    )
                ]
                self.tok_history.clear()
                self.last_telem = None
                self.status_msg = f"Active: {model.card_title} ({'MOCK DEMO' if self.backend.is_mock else 'HW LIVE'})"
                # Always render final 100% loaded frame before switching into Console
                self.render()
                if not getattr(self.backend, "fast_mock", False):
                    time.sleep(0.28)
                self.view = "console"
            elif kind == "load_err":
                err = str(payload)
                self.error_msg = f"Load failed: {err}"
                for st in self.stages:
                    if st.status == "active":
                        st.status = "error"
                        st.detail = err
                self.status_msg = "Press [Esc] or [M] to return to Model Selector."
            elif kind == "prefill_tick":
                tidx, done_i, tot_i, telem = payload  # type: ignore
                self.last_telem = telem
                if tidx < len(self.turns):
                    self.turns[tidx].meta = f"prefill {done_i}/{tot_i} · {telem.fabric_tok_s:.2f} tok/s"
            elif kind == "gen_tok":
                tidx, full_text, telem = payload  # type: ignore
                self.last_telem = telem
                self.tok_history.append(telem.fabric_tok_s)
                if len(self.tok_history) > 64:
                    self.tok_history.pop(0)
                if tidx < len(self.turns):
                    self.turns[tidx].text = full_text
                    self.turns[tidx].meta = f"streaming · {telem.fabric_tok_s:.2f} tok/s fabric · {telem.eff_bw_gbs:.1f} GB/s"
            elif kind == "gen_done":
                tidx, summary = payload  # type: ignore
                self.generating = False
                if tidx < len(self.turns):
                    self.turns[tidx].meta = summary
                self.status_msg = summary
            elif kind == "gen_err":
                tidx, err = payload  # type: ignore
                self.generating = False
                self.error_msg = err
                if tidx < len(self.turns):
                    self.turns[tidx].meta = f"ERROR: {err}"
                self.status_msg = f"Error: {err}"
        return dirty

    # ---- Input Decoding & Key Dispatch ----

    def _read_key(self, timeout: float) -> Optional[str]:
        fd = sys.stdin.fileno()
        r, _, _ = select.select([fd], [], [], timeout)
        if not r:
            return None
        b = os.read(fd, 1)
        if not b:
            return None
        ch = b.decode("utf-8", errors="ignore")
        if ch == "\x1b":
            # Read escape sequence if bytes follow quickly
            seq = ""
            while True:
                r2, _, _ = select.select([fd], [], [], 0.015)
                if not r2:
                    break
                b2 = os.read(fd, 1)
                if not b2:
                    break
                seq += b2.decode("utf-8", errors="ignore")
                if len(seq) >= 5 or (seq and seq[-1].isalpha()) or seq.endswith("~"):
                    break
            if not seq:
                return "ESC"
            mapping = {
                "[A": "UP", "[B": "DOWN", "[C": "RIGHT", "[D": "LEFT",
                "[5~": "PGUP", "[6~": "PGDN", "[H": "HOME", "[F": "END",
                "OP": "F1", "OQ": "F2", "OR": "F3", "OS": "F4", "[21~": "F10",
            }
            return mapping.get(seq, "ESC")
        if ch == "\x03":
            return "CTRL_C"
        if ch in ("\r", "\n"):
            return "ENTER"
        if ch == "\t":
            return "TAB"
        if ch in ("\x7f", "\x08"):
            return "BACKSPACE"
        if ch == "\x15":
            return "CTRL_U"
        return ch

    def _cycle_mode_item(self, row: int, delta: int) -> None:
        if row == 0:
            self.mode.decode_mode = "sampling" if self.mode.decode_mode == "greedy" else "greedy"
        elif row == 1:
            temps = [0.2, 0.5, 0.7, 0.9, 1.1]
            idx = min(range(len(temps)), key=lambda i: abs(temps[i] - self.mode.temperature))
            self.mode.temperature = temps[(idx + delta) % len(temps)]
        elif row == 2:
            ks = [10, 20, 40, 64]
            idx = min(range(len(ks)), key=lambda i: abs(ks[i] - self.mode.top_k))
            self.mode.top_k = ks[(idx + delta) % len(ks)]
        elif row == 3:
            self.mode.burst_idx = (self.mode.burst_idx + delta) % len(BURST_PROFILES)
            self.backend.apply_mode(self.mode)
        elif row == 4:
            keys = [k for k, _ in PROMPT_MODES]
            idx = keys.index(self.mode.prompt_mode)
            self.mode.prompt_mode = keys[(idx + delta) % len(keys)]
        elif row == 5:
            vals = [32, 64, 96, 128, 256]
            idx = min(range(len(vals)), key=lambda i: abs(vals[i] - self.mode.max_new_tokens))
            self.mode.max_new_tokens = vals[(idx + delta) % len(vals)]
        elif row == 6:
            vals = [512, 1024, 2048, 4096]
            idx = min(range(len(vals)), key=lambda i: abs(vals[i] - self.mode.ctx_cap))
            self.mode.ctx_cap = vals[(idx + delta) % len(vals)]
        self.status_msg = f"Mode updated: {self.mode.decode_label} · {self.mode.burst[1]} · {self.mode.prompt_label}"

    def _handle_key(self, key: str) -> None:
        if key == "CTRL_C":
            if self.generating:
                self.cancel_ev.set()
                self.status_msg = "Cancelling generation..."
            else:
                self.running = False
            return

        # Mode Switcher Modal
        if self.show_mode_modal:
            if key in ("ESC", "s", "S", "q", "Q", "F2"):
                self.show_mode_modal = False
            elif key in ("UP", "k"):
                self.mode_cursor = (self.mode_cursor - 1) % 7
            elif key in ("DOWN", "j"):
                self.mode_cursor = (self.mode_cursor + 1) % 7
            elif key in ("LEFT", "h"):
                self._cycle_mode_item(self.mode_cursor, -1)
            elif key in ("RIGHT", "l", " ", "ENTER"):
                self._cycle_mode_item(self.mode_cursor, +1)
            return

        # Loading View
        if self.view == "loading":
            if key in ("ESC", "m", "M") and self.error_msg:
                self.view = "models"
            elif key in ("q", "Q") and self.error_msg:
                self.running = False
            return

        # Model Selector View
        if self.view == "models":
            if key in ("q", "Q"):
                self.running = False
            elif key == "ESC" and self.backend.active_model is not None:
                self.view = "console"
            elif key in ("UP", "k") and self.models:
                self.model_cursor = (self.model_cursor - 1) % len(self.models)
            elif key in ("DOWN", "j") and self.models:
                self.model_cursor = (self.model_cursor + 1) % len(self.models)
            elif key in ("s", "S", "F2"):
                self.show_mode_modal = True
            elif key == "ENTER" and self.models:
                self._start_load(self.models[self.model_cursor])
            elif len(key) == 1 and "1" <= key <= "9":
                idx = int(key) - 1
                if idx < len(self.models):
                    self.model_cursor = idx
                    self._start_load(self.models[idx])
            return

        # Console View
        if self.generating:
            if key == "ESC":
                self.cancel_ev.set()
                self.status_msg = "Cancelling generation..."
            elif key in ("s", "S", "F2"):
                self.show_mode_modal = True
            return

        # Function-key global shortcuts even while typing
        if key == "F2":
            self.show_mode_modal = True
            return
        if key == "F3":
            self.view = "models"
            return
        if key == "F4":
            self.backend.reset_kv()
            self.turns.append(Turn("system", "KV cache reset (pos = 0).", "KV CLEAR"))
            self.status_msg = "KV cache cleared (pos = 0)."
            return
        if key == "F10":
            self.running = False
            return

        if key == "PGUP":
            self.scroll_offset += 6
            return
        if key == "PGDN":
            self.scroll_offset = max(0, self.scroll_offset - 6)
            return

        if key == "TAB":
            self.preset_idx = (self.preset_idx + 1) % len(CURATED_PROMPTS)
            title, pmode, text = CURATED_PROMPTS[self.preset_idx]
            self.mode.prompt_mode = pmode
            self.input_buf = text
            self.input_cursor = len(text)
            self.input_focused = False
            self.status_msg = f"Preset {self.preset_idx + 1}/{len(CURATED_PROMPTS)}: {title} ({pmode}) — press [Enter] to run"
            return

        if self.input_focused:
            if key == "ESC":
                self.input_focused = False
            elif key == "ENTER":
                text = self.input_buf.strip()
                self.input_buf = ""
                self.input_cursor = 0
                self.input_focused = False
                if text or self.mode.prompt_mode == "bench32":
                    self._start_generate(text)
            elif key == "BACKSPACE":
                if self.input_cursor > 0:
                    self.input_buf = self.input_buf[: self.input_cursor - 1] + self.input_buf[self.input_cursor :]
                    self.input_cursor -= 1
            elif key == "LEFT":
                self.input_cursor = max(0, self.input_cursor - 1)
            elif key == "RIGHT":
                self.input_cursor = min(len(self.input_buf), self.input_cursor + 1)
            elif key == "CTRL_U":
                self.input_buf = ""
                self.input_cursor = 0
            elif len(key) == 1 and ord(key) >= 32:
                self.input_buf = self.input_buf[: self.input_cursor] + key + self.input_buf[self.input_cursor :]
                self.input_cursor += 1
            return

        # Command-ready Console state (input_focused == False)
        if key in ("q", "Q"):
            self.running = False
        elif key in ("m", "M"):
            self.view = "models"
        elif key in ("s", "S"):
            self.show_mode_modal = True
        elif key in ("r", "R"):
            self.backend.reset_kv()
            self.turns.append(Turn("system", "KV cache reset (pos = 0).", "KV CLEAR"))
            self.status_msg = "KV cache cleared (pos = 0)."
        elif key in ("b", "B"):
            self._start_generate("", force_bench=True)
        elif key in ("i", "/"):
            self.input_focused = True
            self.input_cursor = len(self.input_buf)
        elif key == "ENTER":
            text = self.input_buf.strip()
            if text or self.mode.prompt_mode == "bench32":
                self.input_buf = ""
                self.input_cursor = 0
                self._start_generate(text)
            else:
                self.input_focused = True
        elif key == "BACKSPACE" and self.input_buf:
            self.input_buf = self.input_buf[:-1]
            self.input_cursor = len(self.input_buf)
        elif key == "CTRL_U":
            self.input_buf = ""
            self.input_cursor = 0
        elif len(key) == 1 and ord(key) >= 32:
            # Typing any non-shortcut character seamlessly starts prompt entry
            self.input_focused = True
            self.input_buf += key
            self.input_cursor = len(self.input_buf)

    # ---- Screen Rendering ----

    def _render_header(self, cols: int) -> List[str]:
        th = self.th
        badge = (
            f"{th.bg_pill_am}{th.amber}{th.bold} ⚠ MOCK DEMO {th.reset}{th.bg_panel}"
            if self.backend.is_mock
            else f"{th.bg_pill_em}{th.emerald}{th.bold} ● SLLM LIVE {th.reset}{th.bg_panel}"
        )
        m = self.backend.active_model
        m_str = f"{th.bold}{th.cyan}{m.card_title}{th.reset}{th.bg_panel} ({m.quant.split('_')[0]})" if m else f"{th.muted}No model loaded"
        line1 = f"{th.bold}{th.cyan}◈ SLLM{th.reset}{th.bg_panel}  {th.sub}{HW_BANNER}"
        line2 = (
            f"  {th.muted}Model:{th.reset}{th.bg_panel} {m_str}  "
            f"{th.muted}·  Decode:{th.reset}{th.bg_panel} {th.text}{self.mode.decode_label}  "
            f"{th.muted}·  AXI:{th.reset}{th.bg_panel} {th.amber}{self.mode.burst[1]}  "
            f"{th.muted}·  Prompt:{th.reset}{th.bg_panel} {th.emerald}{self.mode.prompt_label}"
        )
        return render_box(
            f"{th.bold}{th.cyan}SLLM · RFSoC 4x2{th.reset}",
            [line1, line2],
            cols,
            4,
            th,
            border_fg=th.cyan if not self.backend.is_mock else th.amber,
            right_title=badge,
            fill_bg=th.bg_panel,
        )

    def _render_footer(self, cols: int) -> str:
        th = self.th
        if self.view == "models":
            keys = f"{th.cyan}[↑/↓]{th.sub} Select  {th.cyan}[1-9/Enter]{th.sub} Load Model  {th.cyan}[S]{th.sub} Modes  {th.cyan}[Q]{th.sub} Quit"
        elif self.view == "loading":
            keys = f"{th.amber}Loading weights into PS + PL DDR4...{th.sub}" + (f"  {th.rose}[Esc] Back" if self.error_msg else "")
        elif self.generating:
            keys = f"{th.rose}[Esc]{th.sub} Stop Generation  {th.cyan}[S]{th.sub} Live Mode Switch  {th.muted}Streaming tokens..."
        elif self.input_focused:
            keys = f"{th.emerald}INSERT{th.sub}  {th.cyan}[Enter]{th.sub} Submit  {th.cyan}[Tab]{th.sub} Demo Prompt  {th.cyan}[Esc]{th.sub} Command Mode  {th.cyan}[Ctrl+U]{th.sub} Clear"
        else:
            keys = (
                f"{th.cyan}[I]{th.sub} Type  {th.cyan}[Tab]{th.sub} Demo Prompt  {th.cyan}[Enter]{th.sub} Run  "
                f"{th.cyan}[S]{th.sub} Modes  {th.cyan}[B]{th.sub} Bench 32:32  {th.cyan}[R]{th.sub} Reset KV  "
                f"{th.cyan}[M]{th.sub} Models  {th.cyan}[Q]{th.sub} Quit"
            )
        msg = f"{th.rose}{self.error_msg}" if self.error_msg else f"{th.muted}{self.status_msg}"
        gap = cols - vis_len(keys) - vis_len(msg) - 3
        if gap < 2:
            line = f" {keys}"
        else:
            line = f" {keys}{' ' * gap}{msg}"
        return pad_ansi(f"{th.bg_panel}{line}", cols, th.bg_panel) + th.reset

    def _render_models_view(self, cols: int, body_h: int) -> List[str]:
        th = self.th
        right_w = max(34, min(46, cols // 3)) if cols >= 96 else 0
        left_w = cols - right_w

        # Build left model cards
        card_lines: List[str] = []
        if not self.models:
            card_lines.append(f"  {th.amber}No converted SLLM models found under --models-dir.")
            card_lines.append(f"  {th.sub}Launch with --mock for the 7-model showcase or pass --models-dir <dir>.")
        else:
            max_cards = max(1, (body_h - 3) // 3)
            start = max(0, min(self.model_cursor - max_cards // 2, max(0, len(self.models) - max_cards)))
            inner_w = left_w - 4
            for i in range(start, min(len(self.models), start + max_cards)):
                m = self.models[i]
                sel = i == self.model_cursor
                active = self.backend.active_model is not None and self.backend.active_model.model_id == m.model_id
                bg = th.bg_sel if sel else th.bg_base
                ptr = f"{th.cyan}{th.bold}▸" if sel else f"{th.muted} "
                hot = f"{th.cyan}[{i+1}]" if i < 9 else f"{th.muted}[·]"
                tag = f" {th.muted}({m.variant_tag}){th.reset}{bg}" if (m.variant_tag and m.variant_tag != "rate") else ""
                st_pill = (
                    f"{th.bg_pill_em}{th.emerald}{th.bold} ACTIVE {th.reset}{bg}"
                    if active
                    else f"{th.bg_pill_cy}{th.cyan} READY {th.reset}{bg}"
                )
                title = f"{ptr} {hot} {th.bold}{th.text}{m.family_label} {th.muted}│{th.bold}{th.emerald if sel else th.cyan} {m.size_label}{th.reset}{bg}{tag}"
                pad1 = max(1, inner_w - vis_len(title) - vis_len(st_pill))
                row1 = f"{bg}{title}{' ' * pad1}{st_pill}"

                ps_gb = m.ps_bytes / 1e9
                pl_gb = m.pl_bytes / 1e9
                tot_gb = m.total_bytes / 1e9
                split = m.ps_bytes / max(1, m.ps_bytes + m.pl_bytes)
                sbar = make_split_bar(split, 10, th.emerald, th.cyan, bg)
                row2 = (
                    f"{bg}      {th.sub}W4-g128 {th.text}{tot_gb:.2f} GB "
                    f"{sbar}{bg} {th.emerald}PS {ps_gb:.2f}G{th.sub}/{th.cyan}PL {pl_gb:.2f}G "
                    f"{th.muted}│{th.sub} {m.num_layers}L d={m.d_model} GQA {m.num_q_heads}:{m.num_kv_heads} ctx {m.default_ctx}"
                )
                sep = f"{th.bg_base} {th.border}{'─' * (inner_w - 1)}"
                card_lines.extend([row1, row2, sep])

        left_box = render_box(
            f"{th.bold}{th.cyan}MODEL CATALOG",
            card_lines,
            left_w,
            body_h,
            th,
            border_fg=th.cyan,
            right_title=f"{th.sub}{len(self.models)} packages",
        )
        if right_w == 0:
            return left_box

        # Right inspector panel
        ins: List[str] = []
        if self.models:
            m = self.models[self.model_cursor]
            ins.extend([
                f" {th.bold}{th.emerald}{m.card_title}",
                f" {th.muted}Package : {th.text}{m.model_id}",
                f" {th.muted}Quant   : {th.amber}{m.quant}",
                "",
                f" {th.bold}{th.cyan}ARCHITECTURE",
                f" {th.sub} Layers    : {th.text}{m.num_layers}",
                f" {th.sub} d_model   : {th.text}{m.d_model}  (d_ff={m.d_ff})",
                f" {th.sub} Attention : {th.text}GQA {m.gqa_str} · hd={m.head_dim}",
                f" {th.sub} MLP / PLE : {th.text}{'SwiGLU' if m.use_swiglu else 'GeGLU'}" + (f" · PLE d={m.d_ple}" if m.d_ple else ""),
                f" {th.sub} Vocab/Ctx : {th.text}{m.vocab_size:,} / {m.default_ctx}",
                f" {th.sub} Tokenizer : {th.emerald if m.tokenizer_path else th.amber}{'tokenizer.json' if m.tokenizer_path else 'fallback'}",
                "",
                f" {th.bold}{th.cyan}DUAL-DDR4 PLACEMENT",
                f" {th.emerald} PS DDR4   : {m.ps_bytes/1e9:.2f} GB ({m.ps_pages} × 2 MiB)",
                f" {th.cyan} PL DDR4   : {m.pl_bytes/1e9:.2f} GB (4 GiB MIG)",
                f" {th.sub} Gammas    : {m.gammas_bytes/1024:.0f} KiB (CMA)",
                f" {th.sub} Total     : {th.bold}{th.text}{m.total_bytes/1e9:.2f} GB",
                "",
                f" {th.bold}{th.cyan}HARDWARE (RFSOC 4x2)",
                f" {th.sub} Runtime   : {th.text}SLLM · Powered by Siderix",
                f" {th.sub} Peak BW   : {th.text}38.4 GB/s Dual-DDR4",
                f" {th.sub} HW Ops    : {th.text}ARGMAX · TOPK64 · GQA",
                f" {th.sub} Datapath  : {th.text}Dual-DDR4 W4-g128",
            ])
        right_box = render_box(
            f"{th.bold}{th.sub}INSPECTOR",
            ins,
            right_w,
            body_h,
            th,
            border_fg=th.border,
        )
        return [l + r for l, r in zip(left_box, right_box)]

    def _render_loading_view(self, cols: int, body_h: int) -> List[str]:
        th = self.th
        m = self.loading_model
        title = m.card_title if m else "SLLM Model"
        card_w = min(cols - 4, 102)
        bar_w = max(14, min(22, card_w - 64))
        spin = SPINNER_CHARS[self.spin_idx % len(SPINNER_CHARS)]
        el_all = (self.load_done_at or time.monotonic()) - self.load_started_at

        compact = body_h < 25
        lines: List[str] = [
            f"  {th.bold}{th.cyan}TARGET MODEL :{th.text} {title}   {th.muted}│   {th.sub}Elapsed: {th.amber}{el_all:.2f}s",
        ]
        if not compact:
            lines.extend([f"  {th.border}{'─' * (card_w - 6)}", ""])
        for st in self.stages:
            if st.status == "done":
                ico = f"{th.emerald}{th.bold}✓"
                bfg = th.emerald
            elif st.status == "active":
                ico = f"{th.cyan}{th.bold}{spin}"
                bfg = th.cyan
            elif st.status == "error":
                ico = f"{th.rose}{th.bold}✗"
                bfg = th.rose
            else:
                ico = f"{th.muted}○"
                bfg = th.muted
            bar = make_bar(st.progress, bar_w, bfg, th.border, th.bg_panel)
            pct = f"{int(round(st.progress * 100)):3d}%"
            metrics = ""
            if st.total_mb > 0:
                metrics = f"{st.done_mb:6.0f}/{st.total_mb:.0f} MiB · {st.rate_mbs:5.0f} MB/s"
            elif st.elapsed_s > 0:
                metrics = f"{st.elapsed_s:.2f}s"
            lines.append(f"  {ico} {th.bold if st.status == 'active' else ''}{th.text}{st.title}")
            lines.append(f"     {bar}{th.bg_panel} {th.text}{pct}  {th.amber}{metrics:24s} {th.sub}{st.detail}")
            if not compact:
                lines.append("")

        if m is not None:
            ps_frac = min(1.0, (m.ps_bytes / (4 << 30)) * self.stages[1].progress)
            pl_frac = min(1.0, (m.pl_bytes / (4 << 30)) * self.stages[2].progress)
            mb_w = max(14, (card_w - 30) // 2)
            lines.append(f"  {th.border}{'─' * (card_w - 6)}")
            lines.append(
                f"  {th.emerald}PS DDR4 (4 GiB) {make_bar(ps_frac, mb_w, th.emerald, th.border, th.bg_panel)}{th.bg_panel} "
                f"{th.sub}{m.ps_bytes*self.stages[1].progress/1e9:.2f}/{m.ps_bytes/1e9:.2f} GB"
            )
            lines.append(
                f"  {th.cyan}PL DDR4 (4 GiB) {make_bar(pl_frac, mb_w, th.cyan, th.border, th.bg_panel)}{th.bg_panel} "
                f"{th.sub}{m.pl_bytes*self.stages[2].progress/1e9:.2f}/{m.pl_bytes/1e9:.2f} GB"
            )

        card_h = min(body_h, max(len(lines) + 2, 22))
        box = render_box(
            f"{th.bold}{th.cyan}LIVE WEIGHT-LOADING PIPELINE",
            lines,
            card_w,
            card_h,
            th,
            border_fg=th.rose if self.error_msg else th.cyan,
            right_title=f"{th.amber}MOCK" if self.backend.is_mock else f"{th.emerald}RFSoC 4x2",
            fill_bg=th.bg_panel,
        )
        top_pad = max(0, (body_h - card_h) // 2)
        left_pad = max(0, (cols - card_w) // 2)
        empty = f"{th.bg_base}{' ' * cols}{th.reset}"
        out = [empty] * top_pad
        for row in box:
            rpad = max(0, cols - left_pad - card_w)
            out.append(f"{th.bg_base}{' ' * left_pad}{row}{th.bg_base}{' ' * rpad}{th.reset}")
        while len(out) < body_h:
            out.append(empty)
        return out[:body_h]

    def _render_hud(self, hud_w: int, body_h: int) -> List[str]:
        th = self.th
        t = self.last_telem
        iw = max(18, hud_w - 4)
        lines: List[str] = []

        compact = body_h < 23
        sep = [] if compact else [f" {th.border}{'─' * iw}"]

        # 1. Throughput & Sparkline
        fab_s = f"{t.fabric_tok_s:6.2f}" if t else "  --.-"
        wall_s = f"{t.wall_tok_s:6.2f}" if t else "  --.-"
        lines.append(f" {th.bold}{th.cyan}THROUGHPUT" + (f"  {th.amber}[MOCK]" if self.backend.is_mock else ""))
        lines.append(f"  {th.bold}{th.emerald}{fab_s} tok/s{th.reset}{th.bg_base} {th.sub}fabric  {th.muted}│  {th.text}{wall_s} {th.sub}wall")
        spark = make_sparkline(self.tok_history, iw - 2)
        lines.append(f"  {th.emerald}{spark}")
        if self.tok_history:
            lines.append(
                f"  {th.muted}min {min(self.tok_history):.2f} · avg {sum(self.tok_history)/len(self.tok_history):.2f} · max {max(self.tok_history):.2f}"
            )
        else:
            lines.append(f"  {th.muted}awaiting live tokens...")
        lines.extend(sep)

        # 2. Dual-DDR4 Effective Bandwidth & PS/PL Split
        eff_bw = t.eff_bw_gbs if t else 0.0
        pct = t.peak_pct if t else 0.0
        ps_bw = t.ps_bw_gbs if t else 0.0
        pl_bw = t.pl_bw_gbs if t else 0.0
        ps_frac = ps_bw / max(ps_bw + pl_bw, 1e-6) if t else 0.5
        lines.append(f" {th.bold}{th.cyan}DUAL-DDR4 BANDWIDTH")
        lines.append(f"  {th.bold}{th.text}{eff_bw:5.2f} GB/s{th.reset}{th.bg_base}  {th.amber}{pct:5.1f}%{th.sub} of 38.4 GB/s")
        lines.append(f"  {make_bar(pct / 100.0, iw - 2, th.cyan, th.border, th.bg_base)}")
        lines.append(f"  {make_split_bar(ps_frac, iw - 2, th.emerald, th.cyan, th.bg_base)}")
        lines.append(f"  {th.emerald}PS {ps_bw:5.2f} GB/s ({int(round(ps_frac*100)):2d}%)  {th.cyan}PL {pl_bw:5.2f} GB/s ({int(round((1-ps_frac)*100)):2d}%)")
        lines.extend(sep)

        # 3. Per-Token Latency & Context Bar
        lines.append(f" {th.bold}{th.cyan}LATENCY & KV CONTEXT")
        if t:
            lines.append(f"  {th.sub}Fabric {th.text}{t.fabric_ms:6.2f} ms  {th.sub}Embed {th.text}{t.embed_ms:5.2f} ms")
            lines.append(f"  {th.sub}Host   {th.text}{t.host_ms:6.2f} ms  {th.sub}Wall  {th.amber}{t.wall_ms:5.2f} ms")
            lines.append(f"  {th.sub}Stall  {th.emerald}PS {t.ps_stall_pct:4.1f}%   {th.cyan}PL {t.pl_stall_pct:4.1f}%")
        else:
            lines.append(f"  {th.muted}Fabric   -- ms  Embed  -- ms")
            lines.append(f"  {th.muted}Host     -- ms  Wall   -- ms")
            lines.append(f"  {th.muted}Stall  PS --%   PL --%")
        ctx_f = self.backend.pos / max(1, self.backend.ctx_cap)
        lines.append(f"  {th.sub}KV pos {th.text}{self.backend.pos}/{self.backend.ctx_cap} {th.muted}({ctx_f*100:4.1f}%)")
        lines.append(f"  {make_bar(ctx_f, iw - 2, th.indigo, th.border, th.bg_base)}")
        lines.extend(sep)

        # 4. Active Hardware Mode Summary
        info = self.backend.loaded_info
        lines.append(f" {th.bold}{th.cyan}HARDWARE ENGINE")
        lines.append(f"  {th.sub}Decode : {th.text}{self.mode.decode_label}")
        lines.append(f"  {th.sub}Burst  : {th.amber}{self.mode.burst[1]}")
        lines.append(f"  {th.sub}Prompt : {th.emerald}{self.mode.prompt_label} (max {self.mode.max_new_tokens})")
        if info:
            lines.append(f"  {th.sub}Descs  : {th.text}{info.num_descs} ({info.num_segments} seg) · {'PL' if info.embed_in_pl else 'mmap'} emb")
            lines.append(f"  {th.sub}Engine : {th.muted}Dual-DDR4 50/50 · SLLM")

        return render_box(
            f"{th.bold}{th.emerald}TELEMETRY HUD",
            lines,
            hud_w,
            body_h,
            th,
            border_fg=th.emerald if self.generating else th.border,
            right_title=f"{th.amber}LIVE" if self.generating else f"{th.muted}IDLE",
        )

    def _render_console_view(self, cols: int, body_h: int) -> List[str]:
        th = self.th
        hud_w = max(36, min(46, int(cols * 0.36))) if cols >= 92 else 0
        main_w = cols - hud_w

        input_h = 3
        chat_h = max(6, body_h - input_h)
        wrap_w = max(12, main_w - 6)

        # Render conversation transcript lines
        chat_lines: List[str] = []
        for idx, turn in enumerate(self.turns):
            if turn.role == "user":
                pill = f"{th.bg_pill_cy}{th.cyan}{th.bold} USER {th.reset}{th.bg_base}"
                body_fg = th.text
            elif turn.role == "assistant":
                mlbl = self.backend.active_model.card_title if self.backend.active_model else "SLLM"
                pill = f"{th.bg_pill_em}{th.emerald}{th.bold} {mlbl} {th.reset}{th.bg_base}"
                body_fg = th.text
            elif turn.role == "bench":
                pill = f"{th.bg_pill_am}{th.amber}{th.bold} BENCH {th.reset}{th.bg_base}"
                body_fg = th.amber
            else:
                pill = f"{th.bg_panel}{th.sub} INFO {th.reset}{th.bg_base}"
                body_fg = th.sub
            meta = f" {th.muted}{turn.meta}" if turn.meta else ""
            chat_lines.append(f" {pill}{meta}")
            cursor_ch = "▌" if (self.generating and idx == len(self.turns) - 1 and turn.role == "assistant") else ""
            for wl in wrap_plain(turn.text + cursor_ch, wrap_w):
                chat_lines.append(f"   {body_fg}{wl}")
            chat_lines.append("")

        inner_h = max(1, chat_h - 2)
        max_scroll = max(0, len(chat_lines) - inner_h)
        self.scroll_offset = max(0, min(self.scroll_offset, max_scroll))
        end_idx = len(chat_lines) - self.scroll_offset
        start_idx = max(0, end_idx - inner_h)
        visible_chat = chat_lines[start_idx:end_idx]

        preset_tag = (
            f"{th.amber}Preset {self.preset_idx+1}/{len(CURATED_PROMPTS)}: {CURATED_PROMPTS[self.preset_idx][0]}"
            if self.preset_idx >= 0
            else f"{th.muted}[Tab] Demo Prompts"
        )
        chat_box = render_box(
            f"{th.bold}{th.cyan}PROMPT CONSOLE",
            visible_chat,
            main_w,
            chat_h,
            th,
            border_fg=th.border,
            right_title=preset_tag,
        )

        # Prompt input box
        inp_w = max(8, main_w - 6)
        if self.input_buf:
            before = self.input_buf[: self.input_cursor]
            after = self.input_buf[self.input_cursor :]
            shown = (before + ("█" if self.input_focused else "") + after)
            if len(shown) > inp_w:
                shown = "…" + shown[-(inp_w - 1) :]
            prompt_line = f"{th.cyan}❯ {th.text}{shown}"
        else:
            hint = (
                "Type your prompt and press [Enter]..."
                if self.input_focused
                else "Press [I] to type, [Tab] for curated prompt, [Enter] to run..."
            )
            prompt_line = f"{th.cyan}❯ {th.muted}{hint}"
        inp_box = render_box(
            f"{th.bold}{th.emerald if self.input_focused else th.sub}{'INPUT · INSERT' if self.input_focused else 'INPUT · CMD'}",
            [prompt_line],
            main_w,
            input_h,
            th,
            border_fg=th.emerald if self.input_focused else th.cyan,
            right_title=f"{th.sub}{self.mode.prompt_label}",
            fill_bg=th.bg_panel,
        )
        left_col = chat_box + inp_box
        if hud_w == 0:
            return left_col
        hud_col = self._render_hud(hud_w, body_h)
        return [l + r for l, r in zip(left_col, hud_col)]

    def _overlay_mode_modal(self, frame: List[str], cols: int, rows: int) -> List[str]:
        th = self.th
        mw = min(cols - 4, 74)
        items = [
            ("Decode Mode", self.mode.decode_label, "Hardware GEMV_OP_ARGMAX vs GEMV_OP_TOPK64"),
            ("Temperature", f"{self.mode.temperature:.1f}", "Active in Sampling (HW TOPK64) mode"),
            ("Top-K (≤64)", f"{self.mode.top_k}", "Hardware merges global Top-64 across PS+PL"),
            ("AXI Burst", self.mode.burst[1], "Writes REG_PS_CFG & REG_PL_CFG CSRs live"),
            ("Prompt Mode", self.mode.prompt_label, "Chat template / Raw completion / Bench 32:32"),
            ("Max New Tok", f"{self.mode.max_new_tokens}", "Tokens per generation turn"),
            ("KV Context", f"{self.mode.ctx_cap}", "Applied on next model load"),
        ]
        body: List[str] = [f"  {th.sub}Use ↑/↓ to choose, ←/→ or Space to toggle, Esc/S to close.", ""]
        for i, (k, v, desc) in enumerate(items):
            sel = i == self.mode_cursor
            bg = th.bg_sel if sel else th.bg_panel
            ptr = f"{th.cyan}{th.bold}▸" if sel else " "
            body.append(f"{bg} {ptr} {th.bold if sel else ''}{th.sub}{k:13s} {th.muted}: {th.emerald if sel else th.text}{v}")
            if sel:
                body.append(f"{th.bg_panel}     {th.muted}{desc}")
        body.extend([
            "",
            f"  {th.border}{'─' * (mw - 6)}",
            f"  {th.muted}Dual-DDR4: 50/50 balanced PS + PL weight streaming.",
        ])
        mh = min(rows - 2, len(body) + 2)
        modal = render_box(
            f"{th.bold}{th.amber}HARDWARE MODE SWITCHER",
            body,
            mw,
            mh,
            th,
            border_fg=th.amber,
            right_title=f"{th.sub}[Esc] Close",
            fill_bg=th.bg_panel,
        )
        top = max(1, (rows - mh) // 2)
        left = max(1, (cols - mw) // 2)
        # Replace middle lines cleanly (modal centered on dark backdrop)
        out = list(frame)
        for i, mline in enumerate(modal):
            if 0 <= top + i < len(out):
                rpad = max(0, cols - left - mw)
                out[top + i] = f"{th.bg_base}{' ' * left}{mline}{th.bg_base}{' ' * rpad}{th.reset}"
        return out

    def render(self) -> None:
        self.rows, self.cols = self._term_size()
        cols, rows = self.cols, self.rows
        header = self._render_header(cols)
        body_h = max(8, rows - len(header) - 1)

        if self.view == "models":
            body = self._render_models_view(cols, body_h)
        elif self.view == "loading":
            body = self._render_loading_view(cols, body_h)
        else:
            body = self._render_console_view(cols, body_h)

        footer = [self._render_footer(cols)]
        frame = (header + body + footer)[:rows]
        if self.show_mode_modal:
            frame = self._overlay_mode_modal(frame, cols, rows)

        # Flicker-free synchronized update write
        payload = "\x1b[?2026h\x1b[H" + "\r\n".join(f"{line}\x1b[K" for line in frame) + "\x1b[?2026l"
        os.write(sys.stdout.fileno(), payload.encode("utf-8", errors="replace"))

    # ---- Main Event Loop ----

    def run(self) -> int:
        def _on_winch(_sig, _frm) -> None:
            self.resized = True

        prev_winch = signal.signal(signal.SIGWINCH, _on_winch)
        atexit.register(self._restore_terminal)
        try:
            self._enter_terminal()
            self.render()
            while self.running:
                dirty = self._drain_events()
                if self.resized:
                    self.resized = False
                    dirty = True
                if self.view == "loading" or self.generating:
                    self.spin_idx += 1
                    dirty = True
                if dirty:
                    self.render()
                timeout = 0.05 if (self.view == "loading" or self.generating) else 0.15
                key = self._read_key(timeout)
                if key is not None:
                    self._handle_key(key)
                    self.render()
        finally:
            signal.signal(signal.SIGWINCH, prev_winch)
            self._restore_terminal()
            try:
                self.backend.close()
            except Exception:
                pass
        return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="SLLM interactive terminal UI for AMD RFSoC 4x2")
    ap.add_argument("--mock", action="store_true", help="Run simulated offline preview/demo (displays [MOCK DEMO] banner)")
    ap.add_argument("--fast-mock", action="store_true", help="Accelerate --mock timings (for automated PTY tests)")
    ap.add_argument("--models-dir", type=Path, default=None, help="Directory of converted SLLM model packages")
    ap.add_argument("--hf-models-dir", type=Path, default=None, help="Directory of HuggingFace models containing tokenizer.json")
    ap.add_argument("--bit", type=Path, default=None, help="Path to sllm_rfsoc4x2.bit bitstream (required for live hardware)")
    ap.add_argument("--workdir", type=Path, default=Path("."), help="Working directory for libdcache.so cache")
    ap.add_argument("--driver-dir", type=Path, default=None, help="Directory containing sllm_driver.py & dcache_clean.c")
    ap.add_argument("--model", type=str, default=None, help="Auto-load a model ID or badge on startup")
    ap.add_argument("--ctx", type=int, default=1024, help="Default KV cache context capacity")
    ap.add_argument("--clock-mhz", type=float, default=300.0, help="Fabric clock MHz (default 300.0)")
    ap.add_argument("--reload-bitstream", action="store_true", help="Re-flash bitstream on every model switch")
    ap.add_argument("--remote-url", type=str, default=None, help="Optional HTTP base URL serving weight/PLE files for small-SD boards")
    ap.add_argument("--show-all", action="store_true", help="Include tiny / bisect single-layer packages in catalog")
    ap.add_argument("--no-truecolor", action="store_true", help="Force 256-color ANSI palette")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    models = discover_models(args.models_dir, args.hf_models_dir, show_all=args.show_all, allow_remote=bool(args.remote_url))
    if args.mock and not models:
        models = build_mock_showcase_catalog(args.hf_models_dir)

    if args.mock:
        backend: BaseSllmBackend = MockSllmBackend(clock_mhz=args.clock_mhz, fast_mock=args.fast_mock)
    else:
        if args.bit is None:
            print("Error: --bit <path/to/sllm_rfsoc4x2.bit> is required in live hardware mode (or pass --mock).", file=sys.stderr)
            return 2
        if not models:
            print("Error: no converted SLLM packages found in --models-dir.", file=sys.stderr)
            return 2
        backend = LiveSllmBackend(
            bitstream=args.bit,
            workdir=args.workdir,
            driver_dir=args.driver_dir,
            clock_mhz=args.clock_mhz,
            reload_bitstream=args.reload_bitstream,
            remote_url=args.remote_url,
        )

    mode = ModeConfig(ctx_cap=args.ctx)
    tui = SllmTui(
        backend=backend,
        models=models,
        mode=mode,
        truecolor=not args.no_truecolor,
        initial_model=args.model,
    )
    return tui.run()


if __name__ == "__main__":
    raise SystemExit(main())
