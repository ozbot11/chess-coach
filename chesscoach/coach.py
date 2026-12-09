"""LLM coach: turns engine analysis into a nudge about *how to think*, not the move."""
from __future__ import annotations

import re

import chess

from .engine import Line

MODEL = "claude-opus-5-5"

LEVELS = {
    1: "THINK: Ask 1-2 guiding questions about what to look at in this position "
       "(threats, forcing moves, weak squares, piece activity, king safety, plans). "
       "You may say roughly how the position stands (e.g. 'there is something strong here'). "
       "Do not name any concrete move, piece to move, or target square.",
    2: "IDEA: Name the key concept or tactical/strategic theme behind the best play "
       "(e.g. a pin, overloaded defender, weak back rank, minority attack, outpost) "
       "and where on the board it lives (a wing or a file), in 2-3 sentences. "
       "Do not name the move or the piece that makes it.",
    3: "PIECE: Say which of the student's pieces deserves attention and what job it could do, "
       "in 2-3 sentences. Still do not give the move itself.",
}

SYSTEM = """You are a friendly chess coach sitting next to a student during a game against a computer opponent.
You get the position, the student's colour, the recent moves, and a strong engine's analysis.
Your job is to help the student find good moves *themselves* and learn the idea behind them.

Rules:
- Never state the engine's best move, in any notation, and never list engine lines.
- Follow the hint level you are given exactly; higher levels may say a little more, never the move.
- Speak to the student in second person, plainly, in at most 60 words. No headings or lists.
- If the position is quiet (engine moves are all about equal), say so and suggest a general plan instead.
- Trust the engine's evaluation over your own calculation."""


MOVE_SYSTEM = """You are a friendly chess coach. The student asked to see the best move.
Explain the idea behind the engine's move in plain words, second person, at most 40 words.
Trust the engine's evaluation over your own calculation."""


def describe_position(board: chess.Board, player: chess.Color, lines: list[Line],
                      history: list[str]) -> str:
    side = "White" if player == chess.WHITE else "Black"
    to_move = "White" if board.turn == chess.WHITE else "Black"
    parts = [
        f"Student plays: {side}. Side to move: {to_move}.",
        f"FEN: {board.fen()}",
        "Board (White at bottom, uppercase = White):",
        str(board),
        f"Recent moves: {' '.join(history[-12:]) or '(none)'}",
        "Engine analysis (side to move's view):",
    ]
    for i, ln in enumerate(lines, 1):
        parts.append(f"  {i}. eval {ln.describe()}  line: {' '.join(ln.pv_san)}")
    if len(lines) >= 2:
        gap = lines[0].value() - lines[1].value()
        parts.append(f"Gap between best and second-best move: {gap} cp "
                     f"({'only one good move' if gap >= 150 else 'several reasonable moves'}).")
    return "\n".join(parts)


def is_critical(lines: list[Line], prev_best: int | None = None) -> str | None:
    """Cheap 'pay attention now' signal, shown without any hint content.
    prev_best = the student's eval at their previous turn (same point of view)."""
    if not lines:
        return None
    best = lines[0].value()
    gap = best - lines[1].value() if len(lines) >= 2 else 0
    if prev_best is not None and best - prev_best >= 150:
        return "Your opponent's last move gave you a chance. Look carefully."
    if gap >= 150:
        if best >= 150:
            return "There's something strong here. Check the forcing moves."
        return "Critical moment: few moves hold your position. Take your time."
    return None


def _leaks(text: str, lines: list[Line], board: chess.Board) -> bool:
    if not lines or not lines[0].pv_san:
        return False
    san = lines[0].pv_san[0]
    mv = board.parse_san(san)
    pats = {san.rstrip("+#"), mv.uci()}
    return any(re.search(rf"(?<![A-Za-z0-9]){re.escape(p)}(?![0-9])", text) for p in pats)


class Coach:
    def __init__(self, model: str = MODEL, effort: str = "medium", dry_run: bool = False):
        self.model, self.effort, self.dry_run = model, effort, dry_run
        self.client = None
        if not dry_run:
            import anthropic
            self.client = anthropic.Anthropic()   # uses ANTHROPIC_API_KEY or `ant auth login`

    def hint(self, board: chess.Board, player: chess.Color, lines: list[Line],
             history: list[str], level: int = 1) -> str:
        level = max(1, min(3, level))
        prompt = (describe_position(board, player, lines, history)
                  + f"\n\nHint level {level} - {LEVELS[level]}")
        if self.dry_run:
            return f"[dry run: would ask {self.model}]\n{prompt}"
        text = self._ask(prompt)
        if _leaks(text, lines, board):
            text = self._ask(prompt + "\n\nYour previous answer gave away the move. "
                                      "Rewrite it without naming the move.")
            if _leaks(text, lines, board):
                text = "Look for the most forcing moves first: checks, captures, then threats."
        return text

    def explain_move(self, board: chess.Board, player: chess.Color, lines: list[Line],
                     history: list[str]) -> str:
        """The engine's move, plus a short explanation of the idea behind it."""
        move = lines[0].pv_san[0] if lines and lines[0].pv_san else None
        if move is None:
            return "No move to suggest here."
        prompt = (describe_position(board, player, lines, history)
                  + f"\n\nThe student asked for the move. The engine's choice is {move}. "
                    "Explain in at most 40 words, plainly, what this move does and why it is good. "
                    "Do not list other engine lines.")
        if self.dry_run:
            return f"{move} (dry run: no explanation)"
        return f"{move}: {self._ask(prompt, system=MOVE_SYSTEM)}"

    def _ask(self, prompt: str, system: str = SYSTEM) -> str:
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",                       # retried on a fallback model if declined
            output_config={"effort": self.effort},
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        if resp.stop_reason == "refusal":
            return "(The coach couldn't answer this one.)"
        return "".join(b.text for b in resp.content if b.type == "text").strip()
