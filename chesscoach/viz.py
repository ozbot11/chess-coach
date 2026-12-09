"""Preview windows: what the camera sees, where it thinks the board is, and what it reads."""
from __future__ import annotations

import chess
import cv2
import numpy as np

from .board_vision import SQ, WARP, image_to_square, order_corners

GREEN, RED, YELLOW, WHITE = (60, 200, 60), (40, 40, 230), (0, 210, 255), (255, 255, 255)
_gui_ok = True


def show(name: str, img: np.ndarray) -> int:
    """imshow + waitKey that degrades to 'no window' on OpenCV builds without a GUI."""
    global _gui_ok
    if not _gui_ok:
        return -1
    try:
        cv2.imshow(name, img)
        return cv2.waitKey(1) & 0xFF
    except cv2.error:
        _gui_ok = False
        print("No preview window: this OpenCV has no GUI. Run: pip install opencv-python "
              "(and pip uninstall opencv-python-headless)")
        return -1


def draw_outline(frame: np.ndarray, corners, ok: bool = True) -> np.ndarray:
    out = frame.copy()
    if corners is not None:
        q = order_corners(corners).astype(np.int32)
        cv2.polylines(out, [q], True, GREEN if ok else RED, 4)
        cv2.circle(out, tuple(q[0]), 10, YELLOW, -1)        # top-left marker
    return out


def board_overlay(warped: np.ndarray, placement: str | None, white_bottom: bool,
                  expected: str | None = None) -> np.ndarray:
    """Letters for what was read on each square; red where it differs from the tracked game."""
    out = warped.copy()
    if placement is None:
        return out
    got = chess.Board(placement + " w - - 0 1")
    want = chess.Board(expected + " w - - 0 1") if expected else None
    for r in range(8):
        for c in range(8):
            sq = image_to_square(r, c, white_bottom)
            p = got.piece_at(sq)
            wrong = want is not None and want.piece_at(sq) != p
            if p is None and not wrong:
                continue
            text = p.symbol() if p else "x"
            x, y = c * SQ + SQ - 20, r * SQ + 4           # small tag in the top-right corner of the square
            cv2.rectangle(out, (x, y), (x + 17, y + 19), RED if wrong else (30, 30, 30), -1)
            cv2.putText(out, text, (x + 3, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    return out


def compose(frame: np.ndarray, corners, board_img: np.ndarray | None, lines: list[str],
            ok: bool = True) -> np.ndarray:
    """Camera view (left) + flattened board with readings (right) + status text (bottom)."""
    cam = draw_outline(frame, corners, ok)
    h = WARP
    cam = cv2.resize(cam, (int(cam.shape[1] * h / cam.shape[0]), h), interpolation=cv2.INTER_AREA)
    board = board_img if board_img is not None else np.zeros((WARP, WARP, 3), np.uint8)
    top = np.hstack([cam, board])
    bar = np.full((28 * max(len(lines), 1) + 12, top.shape[1], 3), 25, np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(bar, line[:110], (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 1, cv2.LINE_AA)
    return np.vstack([top, bar])
