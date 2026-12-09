"""Fair-play gate: decides whether live hints are allowed right now.

v1 policy (simple, on purpose):
  * "review"  -> always allowed (game is over / analysis board)
  * "bot"     -> allowed (you say you are playing a computer opponent)
  * anything else -> live hints blocked

The `OpponentDetector` interface is where a real check plugs in later, e.g.
reading the opponent panel of the screen (bot avatar, name in a known bot list,
"Play vs Computer" page title) or an LLM vision check of the side bar. When a
detector is present it overrides the declared mode, so a user can't just type
"bot" to get help against a human.
"""
from __future__ import annotations

from enum import Enum
from typing import Protocol

import numpy as np


class Opponent(Enum):
    BOT = "bot"
    HUMAN = "human"
    UNKNOWN = "unknown"


class OpponentDetector(Protocol):
    def classify(self, frame: np.ndarray) -> Opponent: ...


class FairPlayGate:
    def __init__(self, declared: str = "unknown", detector: OpponentDetector | None = None):
        self.declared = declared
        self.detector = detector

    def check(self, frame: np.ndarray | None = None) -> tuple[bool, str]:
        if self.declared == "review":
            return True, "review mode"
        if self.detector is not None and frame is not None:
            seen = self.detector.classify(frame)
            if seen is Opponent.BOT:
                return True, "opponent detected as a bot"
            return False, f"opponent detected as {seen.value}: live hints are off"
        if self.declared == "bot":
            return True, "declared bot opponent (no detector yet)"
        return False, "live hints only against bots or in review mode"
