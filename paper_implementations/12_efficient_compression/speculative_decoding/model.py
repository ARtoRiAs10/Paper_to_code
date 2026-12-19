"""Speculative decoding with greedy verification (Leviathan et al. 2023).

A small draft model proposes `draft_k` tokens; the target model verifies the
draft in one parallel pass; the accepted prefix + one correction/bonus token is
emitted. Output is *identical* to greedy decoding with the target model.
"""
from __future__ import annotations
from typing import Callable, Dict, List


def greedy_decode(target_fn: Callable[[List[int]], int], prompt: List[int],
                  max_new_tokens: int) -> List[int]:
    """Reference greedy decoding using the target model only."""
    seq = list(prompt)
    for _ in range(max_new_tokens):
        seq.append(int(target_fn(seq)))
    return seq


def speculative_decode(target_fn: Callable[[List[int]], int],
                       draft_fn: Callable[[List[int]], int],
                       prompt: List[int], max_new_tokens: int,
                       draft_k: int = 4) -> tuple:
    """Greedy speculative decoding; returns (sequence, stats)."""
    seq = list(prompt)
    stats = {"accepted": 0, "proposed": 0, "target_rounds": 0,
             "target_tokens": 0, "draft_tokens": 0}
    produced = 0
    while produced < max_new_tokens:
        k = min(draft_k, max_new_tokens - produced)
        # 1) draft proposes k tokens autoregressively
        draft: List[int] = []
        cur = seq[:]
        for _ in range(k):
            tok = int(draft_fn(cur))
            draft.append(tok)
            cur.append(tok)
        stats["draft_tokens"] += len(draft)
        stats["proposed"] += len(draft)

        # 2) target verifies the draft in one parallel pass (one target round)
        stats["target_rounds"] += 1
        stats["target_tokens"] += len(draft) + 1
        accepted = 0
        correction = None
        for i, tok in enumerate(draft):
            ref = int(target_fn(seq + draft[:i]))
            if ref == tok:
                accepted += 1
            else:
                correction = ref
                break
        stats["accepted"] += accepted

        if correction is None:
            # all accepted; target provides a bonus token
            seq.extend(draft)
            produced += len(draft)
            bonus = int(target_fn(seq))
            seq.append(bonus)
            produced += 1
        else:
            seq.extend(draft[:accepted])
            seq.append(correction)
            produced += accepted + 1

    return seq[:len(prompt) + max_new_tokens], stats


if __name__ == "__main__":
    target = lambda s: (s[-1] * 3 + 1) % 20
    draft = target  # perfect draft model
    out, stats = speculative_decode(target, draft, [1], 10, draft_k=4)
    print("speculative:", out, stats)
