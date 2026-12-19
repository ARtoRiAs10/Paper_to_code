"""Reference solution — 04 Reflexion."""
from __future__ import annotations

from typing import Dict, List


class NumberGuessEnv:
    """Toy environment: guess a secret integer in [low, high]."""

    def __init__(self, secret: int = 4, low: int = 1, high: int = 5):
        self.secret = secret
        self.low = low
        self.high = high

    def reset(self):
        return "Guess a number in [%d, %d]." % (self.low, self.high)

    def step(self, guess: int):
        if guess == self.secret:
            return "correct", True
        if guess < self.secret:
            return "too low (guess higher)", False
        return "too high (guess lower)", False


def run_reflexion(env: NumberGuessEnv, llm, max_trials: int = 4) -> Dict:
    """Run trials while accumulating verbal reflections in memory."""
    env.reset()
    reflections: List[str] = []
    trials: List[Dict] = []

    for trial in range(max_trials):
        guess = int(llm.act(reflections))
        feedback, done = env.step(guess)
        trials.append({
            "trial": trial,
            "guess": guess,
            "feedback": feedback,
            "done": bool(done),
        })
        if done:
            return {"success": True, "num_trials": trial + 1,
                    "trials": trials, "reflections": reflections}
        reflection = llm.reflect(str(guess), feedback, False)
        reflections.append(reflection)

    return {"success": False, "num_trials": max_trials,
            "trials": trials, "reflections": reflections}


def run_no_reflection(env: NumberGuessEnv, llm, max_trials: int = 4) -> Dict:
    """Baseline: same agent but memory is always empty (no reflections)."""
    env.reset()
    trials: List[Dict] = []
    for trial in range(max_trials):
        guess = int(llm.act([]))
        feedback, done = env.step(guess)
        trials.append({"trial": trial, "guess": guess,
                       "feedback": feedback, "done": bool(done)})
        if done:
            return {"success": True, "num_trials": trial + 1, "trials": trials}
    return {"success": False, "num_trials": max_trials, "trials": trials}
