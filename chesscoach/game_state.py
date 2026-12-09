"""Turn a stream of noisy board readings into a proper game (full FEN, move list).

Reading pieces gives only the placement. By matching each new stable placement
to a legal move from the previous position we also get side to move, castling
rights, en passant and the move history, which the engine and the coach need.
"""
from __future__ import annotations

from dataclasses import dataclass

import chess


def placement_distance(a: str, b: str) -> int:
    ma, mb = chess.Board(a + " w - - 0 1").piece_map(), chess.Board(b + " w - - 0 1").piece_map()
    return sum(1 for sq in chess.SQUARES if ma.get(sq) != mb.get(sq))


def plausible(placement: str) -> bool:
    """Could this be a real game position? One king each, at most 16 pieces a side."""
    b = chess.Board(placement + " w - - 0 1")
    for color in (chess.WHITE, chess.BLACK):
        if len(b.pieces(chess.KING, color)) != 1 or bin(b.occupied_co[color]).count("1") > 16:
            return False
    return True


class Stabilizer:
    """Per-square majority vote over the last N readings. Filters out piece
    animations, a hand/cursor over the board and one-off misreads.
    Emits a placement only when the voted board changes."""

    def __init__(self, frames: int = 5):
        self.frames = frames
        self.window: list[dict] = []
        self.stable: str | None = None

    def push(self, placement: str) -> str | None:
        self.window.append(chess.Board(placement + " w - - 0 1").piece_map())
        self.window = self.window[-self.frames:]
        if len(self.window) < min(self.frames, 2):
            return None
        voted = chess.Board(None)
        need = len(self.window) // 2 + 1
        for sq in chess.SQUARES:
            counts: dict = {}
            for pm in self.window:
                p = pm.get(sq)
                counts[p] = counts.get(p, 0) + 1
            piece, n = max(counts.items(), key=lambda kv: kv[1])
            if n < need:
                return None               # this square is still changing
            if piece is not None:
                voted.set_piece_at(sq, piece)
        fen = voted.board_fen()
        if fen != self.stable:
            self.stable = fen
            return fen
        return None


@dataclass
class Update:
    kind: str                 # "same" | "move" | "resync" | "unclear"
    moves: list[str]          # SAN of moves applied
    board: chess.Board


class GameTracker:
    """Follows the real game. Each stable reading is explained by the legal move
    (or pair of moves) that best matches it, so a square or two misread doesn't
    derail the game."""

    def __init__(self, fen: str = chess.STARTING_FEN, resync_turn: chess.Color = chess.WHITE,
                 tolerance: int = 2):
        self.board = chess.Board(fen)
        self.resync_turn = resync_turn
        self.tolerance = tolerance
        self._lost = 0

    def update(self, placement: str) -> Update:
        if placement == chess.Board().board_fen() and self.board.move_stack:
            self.board = chess.Board()                      # a new game started
            return Update("resync", [], self.board)
        here = placement_distance(self.board.board_fen(), placement)
        if here == 0:
            return Update("same", [], self.board)
        best = self._best_path(placement)
        if best is not None:
            dist, path = best
            if dist == 0 or (dist <= self.tolerance and dist < here):
                sans = []
                for mv in path:
                    sans.append(self.board.san(mv))
                    self.board.push(mv)
                self._lost = 0
                return Update("move", sans, self.board)
        if here <= self.tolerance:
            return Update("same", [], self.board)           # probably a misread square
        self._lost += 1
        if self._lost < 3:
            return Update("unclear", [], self.board)
        if not plausible(placement):
            return Update("unclear", [], self.board)        # a misread, not a real position
        # stable for a while and no legal sequence explains it: start over from it
        b = chess.Board(placement + " w - - 0 1")
        b.turn = self.resync_turn
        b.set_castling_fen("KQkq")
        b.castling_rights = b.clean_castling_rights()
        self.board, self._lost = b, 0
        return Update("resync", [], self.board)

    def _best_path(self, placement: str):
        """Best (distance, moves) over all 1-move and 2-move continuations.
        Two moves happen when the opponent replies between two stable readings."""
        best = None
        b = self.board
        for mv in list(b.legal_moves):
            b.push(mv)
            d = placement_distance(b.board_fen(), placement)
            if best is None or d < best[0]:
                best = (d, [mv])
            if best[0] > 0:
                for mv2 in list(b.legal_moves):
                    b.push(mv2)
                    d2 = placement_distance(b.board_fen(), placement)
                    if d2 + 1 < best[0] or (d2 == 0 and best[0] > 0):   # prefer the shorter story
                        best = (d2, [mv, mv2])
                    b.pop()
            b.pop()
        return best
