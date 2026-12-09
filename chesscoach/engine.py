"""Thin wrapper around any UCI engine (Stockfish by default, or your own)."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass

import chess
import chess.engine


UNKNOWN_MATE = 99        # some engines report mate as a huge centipawn score with no distance
MATE_CP = 20000


@dataclass
class Line:
    cp: int | None            # centipawns from the side to move's point of view
    mate: int | None          # moves to mate (+ = side to move mates)
    pv_san: list[str]

    def describe(self) -> str:
        if self.mate is not None:
            who = "side to move" if self.mate > 0 else "opponent"
            if abs(self.mate) >= UNKNOWN_MATE:
                return f"forced mate for {who}"
            return f"mate in {abs(self.mate)} for {who}"
        return f"{self.cp / 100:+.2f}"

    def value(self) -> int:
        if self.mate is not None:
            return 10000 - abs(self.mate) if self.mate > 0 else -10000 + abs(self.mate)
        return self.cp or 0


def default_engine_path() -> str | None:
    """CHESS_ENGINE (env or .env) first, then Stockfish on the PATH."""
    if os.environ.get("CHESS_ENGINE"):
        return os.environ["CHESS_ENGINE"]
    return shutil.which("stockfish") or (
        "/usr/games/stockfish" if shutil.which("/usr/games/stockfish") else None)


class Engine:
    def __init__(self, path: str | None = None, threads: int = 2, hash_mb: int = 128):
        path = path or default_engine_path()
        if not path:
            raise RuntimeError("No UCI engine found. Pass --engine PATH, set CHESS_ENGINE in .env, "
                               "or install Stockfish so it is on the PATH.")
        # run from the engine's folder so it finds files kept next to it (opening book, NNUE net)
        self.engine = chess.engine.SimpleEngine.popen_uci(path, cwd=os.path.dirname(os.path.abspath(path)))
        opts = {"Threads": threads, "Hash": hash_mb}
        self.engine.configure({k: v for k, v in opts.items() if k in self.engine.options})
        self.name = self.engine.id.get("name", path)

    def analyse(self, board: chess.Board, seconds: float = 0.5, multipv: int = 3) -> list[Line]:
        if "MultiPV" in self.engine.options or multipv == 1:
            infos = self.engine.analyse(board, chess.engine.Limit(time=seconds), multipv=multipv)
            if isinstance(infos, dict):
                infos = [infos]
            lines = []
            for info in infos:
                cp, mate = _score(info, board.turn)
                pv = info.get("pv", [])
                if not pv:   # engine prints no pv: ask for its move
                    pv = [self.engine.play(board, chess.engine.Limit(time=seconds)).move]
                lines.append(Line(cp, mate, _san_line(board, pv[:6])))
            return lines
        return self._analyse_each_move(board, seconds, multipv)

    def _analyse_each_move(self, board: chess.Board, seconds: float, multipv: int) -> list[Line]:
        """For engines without MultiPV (e.g. Erim's): score every legal move by searching
        the position after it, then keep the best few. The engine's own choice gets a
        full-time search and goes first."""
        best = self.engine.play(board, chess.engine.Limit(time=seconds), info=chess.engine.INFO_SCORE)
        moves = list(board.legal_moves)
        per_move = max(0.02, seconds / max(len(moves), 1))
        scored = []
        for mv in moves:
            board.push(mv)
            try:
                if board.is_checkmate():
                    cp, mate = None, 1
                elif board.is_game_over():
                    cp, mate = 0, None
                else:
                    info = self.engine.analyse(board, chess.engine.Limit(time=per_move))
                    cp, mate = _score(info, board.turn)
                    cp, mate = (-cp if cp is not None else None), (-mate if mate is not None else None)
            finally:
                board.pop()
            scored.append(Line(cp, mate, _san_line(board, [mv])))
        best_san = board.san(best.move) if best.move in board.legal_moves else None
        top = next((l for l in scored if l.pv_san and l.pv_san[0] == best_san), None)
        if top is not None:
            cp, mate = _score(best.info, board.turn) if best.info.get("score") else (None, None)
            if cp is not None or mate is not None:
                top.cp, top.mate = cp, mate
            scored.remove(top)
            scored.sort(key=Line.value, reverse=True)
            return [top] + scored[:multipv - 1]
        scored.sort(key=Line.value, reverse=True)
        return scored[:multipv]

    def close(self):
        self.engine.quit()


def _score(info: dict, turn: chess.Color) -> tuple[int | None, int | None]:
    if "score" not in info:          # e.g. the engine answered straight from its opening book
        return 0, None
    score = info["score"].pov(turn)
    if score.mate() is not None:
        return None, score.mate()
    cp = score.score()
    if cp is not None and abs(cp) >= MATE_CP:
        return None, UNKNOWN_MATE if cp > 0 else -UNKNOWN_MATE
    return cp, None


def _san_line(board: chess.Board, moves) -> list[str]:
    b, out = board.copy(), []
    for mv in moves:
        out.append(b.san(mv))
        b.push(mv)
    return out
