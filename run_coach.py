#!/usr/bin/env python3
"""Camera chess coach - command line.

  # 1. once per camera setup: show the starting position on screen, then
  python run_coach.py calibrate --source 0
  # 2. play (a window opens; keys: h = hint (press again for a stronger hint), m = suggested move, q = quit)
  python run_coach.py live --source 0 --color white --opponent bot
  # or try a single photo / screenshot
  python run_coach.py once --image photo.jpg --color white --turn white --level 2
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import chess
import cv2

from chesscoach import viz
from chesscoach.board_vision import BoardReader, find_board, warp_board
from chesscoach.coach import Coach, is_critical
from chesscoach.engine import Engine
from chesscoach.fairplay import FairPlayGate
from chesscoach.game_state import GameTracker, Stabilizer, plausible


def load_dotenv(path: str = ".env") -> None:
    """Read KEY=value lines from a .env file into the environment (no extra package needed).
    Variables already set in the shell win."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def open_source(src: str):
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        sys.exit(f"Could not open video source {src!r}")
    # lock exposure/focus where the camera driver allows it (screens flicker otherwise)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    return cap


def parse_corners(s: str | None):
    if not s:
        return None
    return [tuple(float(v) for v in p.split(",")) for p in s.split(";")]


def color_arg(s: str) -> chess.Color:
    return chess.WHITE if s.startswith("w") else chess.BLACK


def cmd_calibrate(a):
    reader = BoardReader()
    wb = None if a.white_bottom == "auto" else a.white_bottom == "yes"
    fixed = parse_corners(a.corners)
    if a.image:
        frame = cv2.imread(a.image)
    else:
        frame = _preview_until_ready(a.source, fixed)
        if frame is None:
            print("Calibration cancelled.")
            return
    info = reader.calibrate(frame, white_bottom=wb, corners=fixed)
    reader.save(a.out)
    warped = warp_board(frame, reader.corners)
    cv2.imwrite(a.out.replace(".npz", "_board.png"), warped)
    cv2.imwrite(a.out.replace(".npz", "_frame.jpg"), frame)      # raw camera frame, for debugging
    print(f"Calibrated: {info}\nSaved {a.out} (check the *_board.png crop looks right)")
    bad = info["max_empty"] >= info["min_piece"]
    if bad:
        print("WARNING: some empty squares look like pieces, so this calibration won't read well.\n"
              "Usually the board crop is off (camera moved, or the wrong area was found).\n"
              "Keep the camera still, check *_board.png, and pass --corners if the crop is wrong.")
    placement, _ = reader.read(frame)
    ok = placement == chess.Board().board_fen()
    view = viz.compose(frame, reader.corners,
                       viz.board_overlay(warped, placement, reader.white_bottom, chess.Board().board_fen()),
                       ["Calibrated. " + ("It reads the starting position correctly." if ok else
                                          "Red squares are read wrong: recalibrate."),
                        "White at the " + ("bottom" if reader.white_bottom else "top") + ". Press any key to close."],
                       ok=ok and not bad)
    if viz.show("chess coach - calibration", view) != -1:
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def _preview_until_ready(source: str, fixed_corners):
    """Live camera preview with the detected board outlined. c/space = calibrate, q = cancel."""
    cap = open_source(source)
    corners, n, frame = None, 0, None
    print("Preview open. Put the starting position on screen; press c (or space) to calibrate, q to cancel.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped sending frames.")
                return None
            if n % 10 == 0:                       # board search is slowish, don't do it every frame
                corners = fixed_corners or find_board(frame)[0]
            n += 1
            warped = warp_board(frame, corners) if corners is not None else None
            msg = ("Board found (green outline). Press c to calibrate, q to cancel." if corners is not None
                   else "Looking for the board... make sure the whole board is in view.")
            key = viz.show("chess coach - calibration", viz.compose(frame, corners, warped, [msg], corners is not None))
            if key == -1 and not viz._gui_ok:
                for _ in range(15):                # no window possible: just take a settled frame
                    ok, frame = cap.read()
                return frame
            if key in (ord("q"), 27):
                return None
            if key in (ord("c"), ord(" ")) and corners is not None:
                return frame
    finally:
        cap.release()
        cv2.destroyAllWindows()


def cmd_once(a):
    reader = BoardReader.load(a.calibration)
    frame = cv2.imread(a.image)
    placement, conf = reader.read(frame)
    board = chess.Board(placement + " w - - 0 1")
    board.turn = color_arg(a.turn)
    board.set_castling_fen("KQkq")
    board.castling_rights = board.clean_castling_rights()
    print(f"FEN: {board.fen()}   (read confidence {conf:.2f})\n{board}\n")
    if not board.is_valid():
        print(f"Warning: position looks invalid ({board.status()!r}); check calibration.")
        return
    eng = Engine(a.engine)
    lines = eng.analyse(board, a.think)
    eng.close()
    for ln in lines:
        print(f"  {ln.describe():>10}  {' '.join(ln.pv_san)}")
    coach = Coach(model=a.model, effort=a.effort, dry_run=a.dry_run)
    print("\nCoach:", coach.hint(board, color_arg(a.color), lines, [], a.level))


def terminal_key() -> int:
    """A key pressed in the terminal (Windows only), so hints work without the window focused."""
    try:
        import msvcrt
    except ImportError:
        return -1
    if msvcrt.kbhit():
        return ord(msvcrt.getwch().lower())
    return -1


def cmd_live(a):
    reader = BoardReader.load(a.calibration)
    gate = FairPlayGate(a.opponent)
    player = color_arg(a.color)
    cap = open_source(a.source)
    eng = Engine(a.engine)
    coach = Coach(model=a.model, effort=a.effort, dry_run=a.dry_run)
    stab, game = Stabilizer(a.stable_frames), GameTracker(resync_turn=player)
    level, lines, prev_best, message = 0, [], None, "Waiting for the board..."
    last_printed, last_read, frames, bad_reads = None, None, 0, 0
    print(f"Engine: {eng.name}. Fair play: {gate.check()[1]}")
    print("Press h for a hint (again for a stronger one), m for a suggested move, q to quit. "
          "Keys work in the 'chess coach' window" + (" or in this terminal." if os.name == "nt" else "."))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped sending frames.")
                break
            frames += 1
            placement, conf = reader.read(frame)
            if a.debug and placement != last_read:
                print(f"  [read] {placement}  (confidence {conf:.2f})")
                last_read = placement
            if not plausible(placement):
                bad_reads += 1
                if bad_reads == 30:
                    message = "The board reading looks wrong (too many pieces). Recalibrate, or try --debug."
                continue_reading = False
            else:
                bad_reads, continue_reading = 0, True
            if continue_reading and (new := stab.push(placement)):
                up = game.update(new)
                if a.debug:
                    print(f"  [stable] {new} -> {up.kind}")
                if up.kind in ("move", "same"):
                    reader.learn(frame, game.board.board_fen())   # fix misread squares for next time
                if up.kind == "same" and message.startswith(("Waiting", "Can't")):
                    message = "Board read OK. " + ("Your move." if game.board.turn == player else "Opponent to move.")
                if up.kind == "unclear":
                    message = "Board reading doesn't match a legal move yet..."
                if up.kind in ("move", "resync"):
                    level = 0
                    if up.kind == "move":
                        print("Moves:", " ".join(up.moves))
                    else:
                        print("Lost track; restarted from", game.board.fen())
                    if game.board.turn == player and not game.board.is_game_over():
                        lines = eng.analyse(game.board, a.think)
                        alert = is_critical(lines, prev_best) if gate.check(frame)[0] else None
                        message = alert or "Your move."
                        prev_best = lines[0].value() if lines else None
                    else:
                        lines, message = [], "Opponent to move."
            if frames == 30 and stab.stable is None:
                message = "Can't get a steady board reading. Is the camera still? Try --debug."
            key = terminal_key()
            if not a.headless:
                warped = warp_board(frame, reader.corners)
                overlay = viz.board_overlay(warped, placement, reader.white_bottom, game.board.board_fen())
                status = [message, f"Tracked game: {' '.join(_san_history(game.board)[-8:]) or 'start'}   "
                                   "| h hint  m move  q quit   (red = read differently from the game)"]
                k = viz.show("chess coach", viz.compose(frame, reader.corners, overlay, status))
                key = k if k not in (-1, 255) else key
            if a.headless and a.auto_hint and message != last_printed and game.board.turn == player \
                    and message != "Opponent to move.":
                key = ord("h")
            if message != last_printed:
                print(" ", message)
                last_printed = message
            if key == ord("q"):
                break
            if key == ord("m"):
                allowed, why = gate.check(frame)
                if not allowed:
                    message = why
                elif game.board.turn != player:
                    message = "Moves come on your turn."
                else:
                    print("Finding a move...")
                    lines = lines or eng.analyse(game.board, a.think)
                    message = coach.explain_move(game.board, player, lines, _san_history(game.board))
                    print(f"\n[move] {message}\n")
                    last_printed = message
            if key == ord("h"):
                allowed, why = gate.check(frame)
                if not allowed:
                    message = why
                elif game.board.turn != player:
                    message = "Hints come on your move."
                else:
                    level = min(3, level + 1)
                    print(f"Thinking about a level {level} hint...")
                    lines = lines or eng.analyse(game.board, a.think)
                    history = _san_history(game.board)
                    message = coach.hint(game.board, player, lines, history, level)
                    print(f"\n[hint {level}] {message}\n")
                    last_printed = message
    finally:
        cap.release()
        eng.close()
        if not a.headless:
            cv2.destroyAllWindows()


def _san_history(board: chess.Board) -> list[str]:
    b = chess.Board(board.root().fen()) if board.move_stack else board.copy()
    out = []
    for mv in board.move_stack:
        out.append(b.san(mv))
        b.push(mv)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--calibration", default="calibration.npz")
    common.add_argument("--engine", help="path to a UCI engine (default: stockfish)")
    common.add_argument("--think", type=float, default=0.5, help="engine seconds per position")
    common.add_argument("--model", default="claude-opus-5-5")
    common.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    common.add_argument("--dry-run", action="store_true", help="print the LLM prompt instead of calling it")
    common.add_argument("--color", default="white", help="your colour: white/black")

    c = sub.add_parser("calibrate", help="learn the board + pieces from the starting position")
    c.add_argument("--source", default="0")
    c.add_argument("--image", help="calibrate from a saved photo instead of the camera")
    c.add_argument("--corners", help='"x,y;x,y;x,y;x,y" if auto-detect fails')
    c.add_argument("--white-bottom", default="auto", choices=["auto", "yes", "no"])
    c.add_argument("--out", default="calibration.npz")
    c.set_defaults(fn=cmd_calibrate)

    o = sub.add_parser("once", parents=[common], help="read one image and give a hint")
    o.add_argument("--image", required=True)
    o.add_argument("--turn", default="white")
    o.add_argument("--level", type=int, default=1)
    o.set_defaults(fn=cmd_once)

    lv = sub.add_parser("live", parents=[common], help="watch the camera during a game")
    lv.add_argument("--source", default="0")
    lv.add_argument("--opponent", default="unknown", choices=["bot", "review", "unknown"])
    lv.add_argument("--stable-frames", type=int, default=5)
    lv.add_argument("--headless", action="store_true", help="no window; print to the terminal")
    lv.add_argument("--auto-hint", action="store_true", help="with --headless: a level-1 hint every turn")
    lv.add_argument("--debug", action="store_true", help="print every board reading")
    lv.set_defaults(fn=cmd_live)

    a = p.parse_args()
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    a.fn(a)


if __name__ == "__main__":
    main()
