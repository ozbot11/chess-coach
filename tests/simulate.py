#!/usr/bin/env python3
"""Simulate a webcam pointed at a chess website and measure the vision pipeline.

Renders positions (chess.com-like green theme, square-corner coordinates,
last-move highlight), places the board on a fake browser page, then fakes a
cheap camera: perspective tilt, blur, uneven brightness, noise, JPEG.
Plays random games and checks that the reader + tracker follow every move.
"""
from __future__ import annotations

import argparse
import io
import os
import random
import sys

import cairosvg
import chess
import chess.svg
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chesscoach.board_vision import BoardReader          # noqa: E402
from chesscoach.game_state import GameTracker, Stabilizer  # noqa: E402

COLORS = {"square light": "#eeeed2", "square dark": "#769656",
          "square light lastmove": "#f6f669", "square dark lastmove": "#baca2b"}


def render_board(board: chess.Board, size: int, white_bottom: bool) -> np.ndarray:
    lm = board.peek() if board.move_stack else None
    svg = chess.svg.board(board, size=size, coordinates=False, colors=COLORS, lastmove=lm,
                          orientation=chess.WHITE if white_bottom else chess.BLACK)
    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=size, output_height=size)
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    sq = size / 8
    files, ranks = "abcdefgh", "12345678"
    for i in range(8):   # chess.com-style labels inside the edge squares
        f = files[i] if white_bottom else files[7 - i]
        r = ranks[7 - i] if white_bottom else ranks[i]
        col = (82, 150, 118) if i % 2 == 0 else (210, 238, 238)
        cv2.putText(img, r, (int(3), int(i * sq + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
        col2 = (210, 238, 238) if i % 2 == 0 else (82, 150, 118)
        cv2.putText(img, f, (int((i + 1) * sq - 11), int(size - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col2, 1, cv2.LINE_AA)
    return img


def fake_screen(board_img: np.ndarray) -> np.ndarray:
    scr = np.full((900, 1600, 3), (43, 46, 49), np.uint8)       # chess.com dark grey
    s = board_img.shape[0]
    y0, x0 = 70, 260
    scr[y0:y0 + s, x0:x0 + s] = board_img
    cv2.rectangle(scr, (x0 + s + 40, 70), (1540, 830), (38, 39, 41), -1)   # side panel
    cv2.putText(scr, "Opponent (1500)", (x0, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    cv2.putText(scr, "You (1200)", (x0, y0 + s + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    for i in range(12):
        cv2.putText(scr, f"{i + 1}. e4 e5", (x0 + s + 60, 120 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1)
    return scr


class FakeCamera:
    """Fixed camera at keyboard height looking up at the screen, plus per-frame noise."""

    def __init__(self, rng: random.Random, strength: float = 1.0):
        self.rng, self.k = rng, strength
        w, h = 1600, 900
        j = lambda: rng.uniform(-60, 60) * strength
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        # seen from below: top edge narrower, plus random tilt
        dst = np.float32([[150 + j(), 60 + j()], [1130 + j(), 80 + j()], [1240 + j(), 690 + j()], [40 + j(), 680 + j()]])
        self.H = cv2.getPerspectiveTransform(src, dst)

    def shoot(self, screen: np.ndarray) -> np.ndarray:
        r = self.rng
        H = self.H.copy()
        H[0, 2] += r.uniform(-1.5, 1.5)          # tiny shake
        H[1, 2] += r.uniform(-1.5, 1.5)
        img = cv2.warpPerspective(screen, H, (1280, 720), borderValue=(20, 20, 20)).astype(np.float32)
        xx = np.linspace(0, 1, img.shape[1])[None, :, None]
        img = img * (0.8 + 0.3 * xx) * r.uniform(0.9, 1.1)       # uneven light, exposure drift
        img = cv2.GaussianBlur(img, (0, 0), 0.8 + 0.6 * self.k)
        img += np.random.normal(0, 5 * self.k, img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def frame_of(board, cam, white_bottom, size=560):
    return cam.shoot(fake_screen(render_board(board, size, white_bottom)))


def run(games: int, plies: int, seed: int, white_bottom: bool, strength: float, save: str | None,
        learn: bool = True, frames_per_pos: int = 3):
    rng = random.Random(seed)
    np.random.seed(seed)
    cam = FakeCamera(rng, strength)
    start = chess.Board()
    calib_frame = frame_of(start, cam, white_bottom)
    reader = BoardReader()
    info = reader.calibrate(calib_frame)
    assert reader.white_bottom == white_bottom, "orientation guessed wrong"
    if save:
        os.makedirs(save, exist_ok=True)
        cv2.imwrite(os.path.join(save, "camera_start.jpg"), calib_frame)
    sq_ok = sq_all = boards_ok = boards = moves_tracked = moves_total = 0
    for g in range(games):
        board = chess.Board()
        tracker, stab = GameTracker(), Stabilizer(frames=3)
        for ply in range(plies):
            if board.is_game_over():
                break
            moves = list(board.legal_moves)
            caps = [m for m in moves if board.is_capture(m)]
            board.push(rng.choice(caps if caps and rng.random() < 0.5 else moves))
            moves_total += 1
            for _ in range(frames_per_pos):          # a few camera frames per position
                frame = frame_of(board, cam, white_bottom)
                placement, conf = reader.read(frame)
                truth = board.board_fen()
                b1, b2 = chess.Board(placement + " w - - 0 1"), chess.Board(truth + " w - - 0 1")
                sq_ok += sum(b1.piece_at(s) == b2.piece_at(s) for s in chess.SQUARES)
                sq_all += 64
                boards += 1
                boards_ok += placement == truth
                if new := stab.push(placement):
                    up = tracker.update(new)
                    if learn and up.kind in ("move", "same"):
                        reader.learn(frame, tracker.board.board_fen())
            if save and g == 0 and ply == 20:
                cv2.imwrite(os.path.join(save, "camera_midgame.jpg"), frame)
            moves_tracked += (tracker.board.board_fen(), tracker.board.turn) == (board.board_fen(), board.turn)
    return {
        "calibration": {k: round(v, 3) if isinstance(v, float) else v for k, v in info.items()},
        "square_accuracy": round(sq_ok / sq_all, 4),
        "whole_board_exact": round(boards_ok / boards, 4),
        "tracker_in_sync": round(moves_tracked / moves_total, 4),
        "frames": boards,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--plies", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--strength", type=float, default=1.0, help="camera noise / tilt multiplier")
    ap.add_argument("--black", action="store_true", help="board shown from Black's side")
    ap.add_argument("--save", help="folder to save sample camera frames")
    ap.add_argument("--no-learn", action="store_true", help="don't learn from confirmed positions")
    a = ap.parse_args()
    print(run(a.games, a.plies, a.seed, not a.black, a.strength, a.save, not a.no_learn))
