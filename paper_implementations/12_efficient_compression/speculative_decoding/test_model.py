import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from model import greedy_decode, speculative_decode


def _target(seq):
    return (seq[-1] * 3 + 1) % 20


def test_matches_greedy_with_perfect_draft():
    greedy = greedy_decode(_target, [1], 12)
    out, stats = speculative_decode(_target, _target, [1], 12, draft_k=4)
    assert out == greedy
    assert stats["target_rounds"] < 12  # fewer target rounds than tokens


def test_matches_greedy_with_bad_draft():
    def bad_draft(seq):
        return (seq[-1] * 3 + 2) % 20  # always off-by-one vs target
    greedy = greedy_decode(_target, [1], 10)
    out, stats = speculative_decode(_target, bad_draft, [1], 10, draft_k=4)
    assert out == greedy
    assert stats["accepted"] == 0


def test_matches_greedy_with_partially_correct_draft():
    def partial_draft(seq):
        # correct every other step
        if len(seq) % 2 == 0:
            return _target(seq)
        return (seq[-1] + 5) % 20
    greedy = greedy_decode(_target, [3, 4], 15)
    out, stats = speculative_decode(_target, partial_draft, [3, 4], 15, draft_k=4)
    assert out == greedy


def test_output_length_and_prompt_preserved():
    prompt = [2, 5]
    out, _ = speculative_decode(_target, _target, prompt, 7, draft_k=3)
    assert out[:2] == prompt
    assert len(out) == 2 + 7


def test_draft_k_effect_on_rounds():
    _, stats1 = speculative_decode(_target, _target, [1], 12, draft_k=1)
    _, stats4 = speculative_decode(_target, _target, [1], 12, draft_k=4)
    assert stats4["target_rounds"] <= stats1["target_rounds"]
