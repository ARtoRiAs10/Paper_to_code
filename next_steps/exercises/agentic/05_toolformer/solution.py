"""Reference solution — 05 Toolformer."""
from __future__ import annotations

from typing import Dict, List


def compute_loss(text: str, target: str) -> float:
    """Toy loss: 0 if the target answer appears in text, else 1."""
    return 0.0 if str(target) in text else 1.0


def annotate_example(llm, text: str, target: str, tools: Dict, threshold: float = 0.5) -> Dict:
    """Propose API calls, keep those that reduce the toy loss by >= threshold.

    Returns {'annotated', 'kept_calls', 'loss_before', 'loss_after'}.
    """
    loss_before = compute_loss(text, target)
    current = text
    loss = loss_before
    kept: List[Dict] = []

    candidates = sorted(llm.propose_api_calls(text),
                        key=lambda c: -c["position"])  # right-to-left keeps indices valid

    for cand in candidates:
        tool_fn = tools.get(cand["tool"])
        if tool_fn is None:
            continue
        try:
            result = str(tool_fn(cand["arg"]))
        except Exception:  # noqa: BLE001
            continue
        end = cand["position"] + cand["length"]
        insertion = f" [{cand['tool']}({cand['arg']}) -> {result}]"
        candidate_text = current[:end] + insertion + current[end:]
        new_loss = compute_loss(candidate_text, target)
        if loss - new_loss >= threshold:
            kept.append({
                "position": cand["position"],
                "length": cand["length"],
                "tool": cand["tool"],
                "arg": cand["arg"],
                "result": result,
            })
            current = candidate_text
            loss = new_loss

    kept.sort(key=lambda c: c["position"])
    return {
        "annotated": current,
        "kept_calls": kept,
        "loss_before": loss_before,
        "loss_after": loss,
    }
