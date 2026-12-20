#!/usr/bin/env python3
"""
Lossless Speculative Decoding & Self-Speculative Verification Engine for SLLM ("SLL1").

Leverages SLLM's native hardware `B = 1..8` batched verification (`OP_GEMV_RUN`
with `ARGMAX` or `TOPK64` global 2-core reduction) — a major capability beyond
decode-only (`B = 1`) accelerators such as Hummingbird (`arXiv:2507.03308`).

Throughput Accounting:
  - Always reports BOTH:
      1. `verified_pos_per_s`: raw verified positions / second (`B / T_verify`),
      2. `committed_tok_per_s`: actual lossless accepted tokens / second (`E[accept] / T_step`),
      3. `acceptance_rate`: fraction of draft tokens accepted by the target distribution,
      4. `draft_overhead_ms`: exact draft generation + host sampling time.
  - Respects the hardware compute-vs-bandwidth crossover:
      With 256 MACs/clk @ 300 MHz (`76.8 GMAC/s`), Llama-3-8B (`~7.5G` active linear params)
      is bandwidth-bound at `B = 1` and approaches the compute ceiling around `B = 2`.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

import numpy as np


@dataclass
class SpecStats:
    steps: int = 0
    draft_tokens: int = 0
    accepted_draft_tokens: int = 0
    committed_tokens: int = 0
    verify_ms: float = 0.0
    draft_ms: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted_draft_tokens / max(self.draft_tokens, 1)

    @property
    def mean_tokens_per_step(self) -> float:
        return self.committed_tokens / max(self.steps, 1)

    @property
    def verified_pos_per_s(self) -> float:
        tot_pos = self.draft_tokens + self.steps
        return tot_pos / max((self.verify_ms + self.draft_ms) / 1000.0, 1e-9)

    @property
    def committed_tok_per_s(self) -> float:
        return self.committed_tokens / max((self.verify_ms + self.draft_ms) / 1000.0, 1e-9)


def softmax_f64(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64) / max(temperature, 1e-6)
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.sum(ex)


def verify_speculative_greedy(
    draft_ids: Sequence[int],
    target_argmax: Sequence[int],
) -> Tuple[List[int], int]:
    """
    Exact lossless greedy verification (`temperature = 0`).
    `target_argmax` has length `K + 1`:
      - `target_argmax[i]` for `0 <= i < K` is the target's greedy prediction for `draft_ids[i]`
      - `target_argmax[K]` is the bonus token if all `K` draft tokens match!
    Returns `(committed_tokens, num_accepted_draft)`.
    """
    k = len(draft_ids)
    assert len(target_argmax) == k + 1
    out: List[int] = []
    acc = 0
    for i in range(k):
        if target_argmax[i] == draft_ids[i]:
            out.append(int(draft_ids[i]))
            acc += 1
        else:
            out.append(int(target_argmax[i]))
            return out, acc
    out.append(int(target_argmax[k]))
    return out, acc


def verify_speculative_rejection(
    draft_ids: Sequence[int],
    draft_probs: Sequence[np.ndarray],
    target_probs: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> Tuple[List[int], int]:
    """
    Exact lossless Leviathan / Chen et al. rejection sampling using hardware `TOPK64`
    (or full logit) distributions. Mathematically preserves the exact target distribution `p(x)`.
    """
    k = len(draft_ids)
    assert len(draft_probs) == k and len(target_probs) == k + 1
    out: List[int] = []
    acc = 0
    for i in range(k):
        tok = int(draft_ids[i])
        p = float(target_probs[i][tok])
        q = max(float(draft_probs[i][tok]), 1e-12)
        if rng.random() < min(1.0, p / q):
            out.append(tok)
            acc += 1
        else:
            residual = np.maximum(target_probs[i] - draft_probs[i], 0.0)
            s = float(np.sum(residual))
            if s > 1e-12:
                residual /= s
                out.append(int(rng.choice(len(residual), p=residual)))
            else:
                out.append(int(np.argmax(target_probs[i])))
            return out, acc
    # All K accepted -> sample bonus token directly from target_probs[K]
    p_bonus = target_probs[k] / max(float(np.sum(target_probs[k])), 1e-12)
    out.append(int(rng.choice(len(p_bonus), p=p_bonus)))
    return out, acc


def run_self_test() -> None:
    rng = np.random.default_rng(42)

    # 1. Exact greedy verification tests
    toks, acc = verify_speculative_greedy([10, 20, 30, 40], [10, 20, 99, 40, 50])
    assert toks == [10, 20, 99] and acc == 2
    toks2, acc2 = verify_speculative_greedy([10, 20, 30], [10, 20, 30, 77])
    assert toks2 == [10, 20, 30, 77] and acc2 == 3

    # 2. Exact rejection sampling distribution preservation test (Chi-square / L1 check!)
    p = np.array([0.45, 0.30, 0.15, 0.10], dtype=np.float64)
    q = np.array([0.20, 0.50, 0.20, 0.10], dtype=np.float64)
    counts = np.zeros(4, dtype=np.int64)
    n_trials = 40_000
    for _ in range(n_trials):
        d_tok = int(rng.choice(4, p=q))
        emitted, _ = verify_speculative_rejection([d_tok], [q], [p, p], rng)
        counts[emitted[0]] += 1
    emp = counts / n_trials
    l1_err = float(np.sum(np.abs(emp - p)))
    assert l1_err < 0.02, f"Rejection sampling distribution drifted: emp={emp}, p={p}, L1={l1_err}"

    print(f"PASS spec_decode.py --self-test (greedy exact, rejection L1={l1_err:.4f} < 0.02)")


def main() -> None:
    ap = argparse.ArgumentParser(description="SLLM Lossless Speculative Decoding Engine")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()


if __name__ == "__main__":
    main()
