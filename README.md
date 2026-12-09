# Camera chess coach (v1 prototype)

A small camera at keyboard height watches the chess website on your screen. The
program reads the position, asks a chess engine what is going on, and an LLM
turns that into a **hint about how to think**, not the move.

```
 webcam ──► board_vision ──► game_state ──► engine (UCI) ──► coach (LLM) ──► hint on screen
 (photo)    find board,      voting +       Stockfish or     Claude: guiding
            read pieces      legal-move     your engine      question / idea /
            → placement      tracking → FEN multi-PV lines   which piece, never the move
                                   ▲
                       fairplay gate: hints only vs bots or in review mode
```

## How each part works

| Part | File | What it does |
|---|---|---|
| Board finding | `chesscoach/board_vision.py` | Searches the frame for a quadrilateral that looks like an 8×8 checkerboard, then snaps its corners to the grid lines so squares don't bleed into each other. Corners are saved, since the camera doesn't move. |
| Piece reading | same | Each square's own background colour comes from its corners, so light, dark and highlighted (last-move) squares all work. The piece silhouette gives the type (nearest match), and the share of dark pixels gives white or black. |
| Calibration | same | Show the starting position once. The program learns that board theme, piece set and camera angle, so no training data is needed. During play it also learns from squares it misread once the game tracker knows the truth. |
| Game tracking | `chesscoach/game_state.py` | Votes per square over the last few frames, so piece animations and the cursor are ignored. It then explains each new position by the legal move, or two moves, that best fits. That gives side to move, castling, en passant and the move list. One or two misread squares don't break it. |
| Engine | `chesscoach/engine.py` | Any UCI engine via python-chess, with the top 3 lines. Works with [Erim's engine](https://github.com/ozbot11/chessengine): it has no MultiPV, so the coach scores each legal move with a short search and puts the engine's own choice first. Its huge "mate" centipawn scores are read as forced mate. |
| Coach | `chesscoach/coach.py` | Claude (`claude-opus-5-5`) gets the position, the engine lines and a hint level: **1** a guiding question, **2** the theme or concept, **3** which piece deserves attention. A guard checks the reply and rewrites it if it names the best move. It also gives a free "critical moment" alert, with no content, when only one move works or your opponent just blundered. |
| Fair play | `chesscoach/fairplay.py` | Live hints only when you say the opponent is a bot (`--opponent bot`), or in `review` mode. There is an `OpponentDetector` interface for the later layer that reads the opponent from the screen and overrides what the user claims. |

## Results on simulated camera photos

`tests/simulate.py` renders a chess.com-like page (green theme, labels inside the
squares, last-move highlight) and fakes a cheap webcam looking up at the screen:
perspective tilt, blur, uneven light, noise, JPEG. It then plays random games.

| Run | Squares read right | Whole board right in one frame | Game tracked correctly |
|---|---|---|---|
| White at bottom, 3 games | 99.8% | 89% | 100% |
| Black at bottom | 99.9% | 97% | 100% |
| 1.5× more noise and tilt | 99.8% | 91% | 100% |

A run on a simulated video of a game (`live --headless`) followed all 16 moves,
including an underpromotion. **These are simulated photos. Real camera tests are next.**

## Hardware suggestion (v1)

* **Camera:** any 1080p USB webcam with *manual or lockable focus and exposure*
  (Logitech C920 class), on a mini tripod or clamp at keyboard height, aimed at the board.
  Autofocus and auto-exposure hunting on a bright screen is the main real-world
  problem, so lock them in the camera settings app.
* **Computer:** the laptop you play on can run everything. Stockfish needs very little,
  and the LLM runs in the cloud.
* **Later, standalone:** Raspberry Pi 5 + Camera Module 3 running the vision part,
  sending FENs to the engine computer over the network. Glasses come later.
* Honest note: if the camera watches *the same computer* it runs on, a screen
  capture would be simpler and more accurate. The camera path is still the right one for the
  glasses idea and for games on a phone or tablet. Adding a `--source screen` mode is easy.

## Setup and use

```bash
pip install -r requirements.txt          # plus Stockfish: brew install stockfish / apt install stockfish
ant auth login                           # or copy .env.example to .env and put your API key in it

# once per camera position: put the starting position on screen
python run_coach.py calibrate --source 0          # check calibration_board.png looks right
# if the board isn't found: --corners "x1,y1;x2,y2;x3,y3;x4,y4"

# play a bot: a window shows the board; press h for a hint, again for a stronger one, m for a suggested move, q to quit
python run_coach.py live --source 0 --color white --opponent bot

# or one photo/screenshot
python run_coach.py once --image photo.jpg --color black --turn black --level 2
# Erim's engine (build it with CMake first; book.bin / nn.bin next to the binary are picked up):
#   --engine ../chessengine/build/chess_engine
# no API key yet: add --dry-run to see the prompt the coach would send
```

Tests: `python tests/simulate.py --games 3` (add `--black`, `--strength 1.5`, `--save examples`).

## Guesses I made (please correct)

* The coach uses Claude `claude-opus-5-5` at medium effort. The hint prompts are first drafts.
* Live hints only against bots, by your own declaration, until the bot detector exists.
* Hints are on demand (press h) plus short "critical moment" alerts, not every move.
* You start tracking from the starting position. Mid-game start works, but needs `once` or a resync.
* Window display via OpenCV. A nicer overlay or voice output can come later.

## Known gaps

* Not yet tried on a real camera or real chess.com piece sets (neo, etc.).
* Board auto-detection can fail on busy pages. Fixed corners are the fallback.
* Premoves and arrows drawn on the board aren't handled specially.
* No bot vs human detection yet (interface only).
