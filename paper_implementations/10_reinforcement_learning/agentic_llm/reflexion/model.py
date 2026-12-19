"""Reflexion: verbal self-reflection across trials (Shinn et al. 2023)."""
from __future__ import annotations
from typing import Dict, List, Optional


class NumberGuessEnv:
    def __init__(self, secret: int = 4, low: int = 1, high: int = 5):
        self.secret, self.low, self.high = secret, low, high

    def reset(self):
        return f"Guess a number in [{self.low}, {self.high}]."

    def step(self, guess: int):
        if guess == self.secret:
            return "correct", True
        return ("too low (guess higher)", False) if guess < self.secret else ("too high (guess lower)", False)


class MockReflexiveLLM:
    def __init__(self, low: int = 1, high: int = 5):
        self.low, self.high = low, high
        self.last_guess: Optional[int] = None

    def act(self, reflections: List[str]) -> str:
        if reflections and self.last_guess is not None:
            last = reflections[-1].lower()
            if "higher" in last or "too low" in last:
                self.low = max(self.low, self.last_guess + 1)
            elif "lower" in last or "too high" in last:
                self.high = min(self.high, self.last_guess - 1)
        guess = self.low if not reflections else (self.low + self.high) // 2
        self.last_guess = guess
        return str(guess)

    def reflect(self, guess: str, feedback: str, success: bool) -> str:
        if success:
            return f"Guess {guess} was correct."
        fb = feedback.lower()
        if "low" in fb:
            return f"The guess {guess} was too low. I should try higher."
        if "high" in fb:
            return f"The guess {guess} was too high. I should try lower."
        return f"The guess {guess} was wrong: {feedback}"


def run_reflexion(env: NumberGuessEnv, llm, max_trials: int = 4) -> Dict:
    env.reset()
    reflections: List[str] = []
    trials: List[Dict] = []
    for trial in range(max_trials):
        guess = int(llm.act(reflections))
        feedback, done = env.step(guess)
        trials.append({"trial": trial, "guess": guess, "feedback": feedback, "done": bool(done)})
        if done:
            return {"success": True, "num_trials": trial + 1, "trials": trials,
                    "reflections": reflections}
        reflections.append(llm.reflect(str(guess), feedback, False))
    return {"success": False, "num_trials": max_trials, "trials": trials,
            "reflections": reflections}


def run_no_reflection(env: NumberGuessEnv, llm, max_trials: int = 4) -> Dict:
    env.reset()
    trials = []
    for trial in range(max_trials):
        guess = int(llm.act([]))
        feedback, done = env.step(guess)
        trials.append({"trial": trial, "guess": guess, "feedback": feedback, "done": bool(done)})
        if done:
            return {"success": True, "num_trials": trial + 1, "trials": trials}
    return {"success": False, "num_trials": max_trials, "trials": trials}


if __name__ == "__main__":
    res = run_reflexion(NumberGuessEnv(4), MockReflexiveLLM(1, 5), max_trials=4)
    print("trials:", res["num_trials"], "success:", res["success"])
