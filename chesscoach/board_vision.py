"""Find a 2D chess board in a camera frame and read the pieces on it.

Pipeline:
  1. locate the board (auto checkerboard search, or 4 fixed corners you set once)
  2. warp it to a flat 512x512 image (64 px per square)
  3. per square: estimate the square's own background colour from its corners,
     mark the pixels that differ from it as "piece", and build a small feature
     (piece mask + piece brightness). Using the square's own background makes the
     feature the same on light, dark and last-move-highlighted squares.
  4. classify with nearest neighbour against examples captured during calibration
     (the starting position, where every square's content is known).

Calibration means any piece set / board theme / camera works without training data.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import chess
import cv2
import numpy as np

CALIBRATION_VERSION = 3   # bump when square features change; old calibrations must be redone
WARP = 512
SQ = WARP // 8
CHROMA_WEIGHT = np.array([1.0, 2.0, 2.0], np.float32)
FEAT = 16                 # feature grid size per square
FG_THRESHOLD = 38.0       # colour distance (0-441) that counts as "not background"
EDGE = 0.13               # ignore a border (blur from the neighbouring square)
CORNER = 0.18             # fraction of a square treated as corner (labels live there)


# ---------------------------------------------------------------- geometry

def order_corners(pts) -> np.ndarray:
    """Return corners as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(1)
    d = (pts[:, 1] - pts[:, 0])
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]],
                    dtype=np.float32)


def warp_board(frame: np.ndarray, corners) -> np.ndarray:
    dst = np.array([[0, 0], [WARP - 1, 0], [WARP - 1, WARP - 1], [0, WARP - 1]], np.float32)
    m = cv2.getPerspectiveTransform(order_corners(corners), dst)
    return cv2.warpPerspective(frame, m, (WARP, WARP), flags=cv2.INTER_AREA)


def _corner_patches(crop: np.ndarray) -> list[np.ndarray]:
    h, w = crop.shape[:2]
    m = max(2, int(min(h, w) * 0.12))
    o = max(1, int(min(h, w) * 0.08))   # skip the edge: grid lines and camera blur from the neighbour
    return [crop[o:o + m, o:o + m], crop[o:o + m, w - o - m:w - o],
            crop[h - o - m:h - o, o:o + m], crop[h - o - m:h - o, w - o - m:w - o]]


def square_background(crop: np.ndarray) -> np.ndarray:
    """Colour of the square itself, from its 4 corner patches.
    Takes the patch that agrees best with the others, so a coordinate label or a
    blurred border in one or two corners doesn't spoil it."""
    meds = np.array([np.median(p.reshape(-1, crop.shape[2]), axis=0) for p in _corner_patches(crop)])
    d = np.linalg.norm(meds[:, None] - meds[None], axis=2)
    d.sort(axis=1)
    return meds[int(np.argmin(d[:, 1] + d[:, 2]))]


def _grid_fit(profile: np.ndarray) -> tuple[float, float]:
    """Find offset and square size whose 7 inner grid lines hit the strongest edges."""
    best = (-1.0, 0.0, float(SQ))
    for size in np.arange(SQ * 0.85, SQ * 1.15, 0.25):
        for off in np.arange(-SQ * 0.4, SQ * 0.4, 0.5):
            idx = np.round(off + size * np.arange(1, 8)).astype(int)
            if idx.min() < 1 or idx.max() >= len(profile) - 1:
                continue
            v = float(profile[idx].sum())
            if v > best[0]:
                best = (v, off, size)
    return best[1], best[2]


def refine_corners(frame: np.ndarray, corners, rounds: int = 2) -> np.ndarray:
    """Snap the corners so the warped grid lines up with the squares' edges.
    Contour corners are often a few pixels off, which would mix neighbouring squares."""
    q = order_corners(corners)
    dst = np.array([[0, 0], [WARP - 1, 0], [WARP - 1, WARP - 1], [0, WARP - 1]], np.float32)
    for _ in range(rounds):
        m = cv2.getPerspectiveTransform(q, dst)
        w = cv2.warpPerspective(frame, m, (WARP, WARP), flags=cv2.INTER_AREA)
        g = cv2.GaussianBlur(cv2.cvtColor(w, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
        gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
        px = np.median(gx, axis=0)          # grid lines run through every row; pieces don't
        py = np.median(gy, axis=1)
        ox, sx = _grid_fit(px)
        oy, sy = _grid_fit(py)
        pts = np.array([[[ox, oy], [ox + 8 * sx, oy], [ox + 8 * sx, oy + 8 * sy], [ox, oy + 8 * sy]]], np.float32)
        q = cv2.perspectiveTransform(pts, np.linalg.inv(m))[0]
    return order_corners(q)


def square_background_field(crop: np.ndarray) -> np.ndarray:
    """Per-pixel background as a robust plane fitted to 8 small patches (corners and edge
    middles), so uneven light or glare across a square isn't mistaken for a piece.
    Patches that don't fit (a coordinate label, the foot of a piece) are dropped."""
    h, w, ch = crop.shape
    m = max(2, int(min(h, w) * 0.10))
    o = max(1, int(min(h, w) * 0.08))
    xs = {0: o, 1: (w - m) // 2, 2: w - o - m}
    ys = {0: o, 1: (h - m) // 2, 2: h - o - m}
    pts, vals = [], []
    for gy in range(3):
        for gx in range(3):
            if gx == 1 and gy == 1:
                continue
            patch = crop[ys[gy]:ys[gy] + m, xs[gx]:xs[gx] + m].reshape(-1, ch)
            pts.append(((xs[gx] + m / 2) / w, (ys[gy] + m / 2) / h))
            vals.append(np.median(patch, axis=0))
    pts, vals = np.array(pts, np.float32), np.array(vals, np.float32)
    keep = np.ones(len(pts), bool)
    for _ in range(3):
        a = np.c_[np.ones(keep.sum()), pts[keep]]
        coef, *_ = np.linalg.lstsq(a, vals[keep], rcond=None)
        resid = np.linalg.norm(np.c_[np.ones(len(pts)), pts] @ coef - vals, axis=1)
        resid[~keep] = -1
        worst = int(np.argmax(resid))
        if resid[worst] < 10 or keep.sum() <= 5:
            break
        keep[worst] = False
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    return coef[0] + coef[1] * xx[..., None] + coef[2] * yy[..., None]


def checker_score(warped: np.ndarray) -> float:
    """How much this warped image looks like an 8x8 alternating board."""
    g = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = np.zeros((8, 8), np.float32)
    for r in range(8):
        for c in range(8):
            crop = g[r * SQ:(r + 1) * SQ, c * SQ:(c + 1) * SQ][..., None]
            bg[r, c] = square_background(crop)[0]
    pattern = np.indices((8, 8)).sum(0) % 2
    a, b = bg[pattern == 0], bg[pattern == 1]
    spread = np.concatenate([a - np.median(a), b - np.median(b)])
    spread = float(np.median(np.abs(spread))) + 2.0
    return abs(float(np.median(a) - np.median(b))) / spread


def find_board(frame: np.ndarray, min_area_frac: float = 0.02) -> tuple[np.ndarray | None, float]:
    """Search for the board quadrilateral. Returns (corners, score) or (None, 0)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    maps = []
    edges = cv2.Canny(gray, 30, 90)
    maps.append(cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2))
    maps.append(cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 51, 5))
    maps.append(cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 51, 5))
    area_min = min_area_frac * frame.shape[0] * frame.shape[1]
    cands = []
    for mp in maps:
        contours, _ = cv2.findContours(mp, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < area_min:
                continue
            hull = cv2.convexHull(cnt)
            approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
            if len(approx) != 4:
                continue
            q = order_corners(approx)
            sides = [np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]
            if min(sides) / max(sides) < 0.5:      # a board is roughly square even in perspective
                continue
            cands.append((q, cv2.contourArea(q)))
    scored = []
    for q, area in cands:
        s = checker_score(warp_board(frame, q))
        if s > 2.5:
            scored.append((s, area, q))
    if not scored:
        return None, 0.0
    best = max(s for s, _, _ in scored)
    # among good-looking quads take the largest (a 4x4 sub-block can also look like a board)
    s, _, q = max((x for x in scored if x[0] >= 0.6 * best), key=lambda x: x[1])
    q = refine_corners(frame, q)
    return q, checker_score(warp_board(frame, q))


# ---------------------------------------------------------------- features

def square_feature(crop: np.ndarray, fg_threshold: float = FG_THRESHOLD) -> tuple[np.ndarray, float, float]:
    """Background-invariant description of one square crop (BGR).

    Returns (shape, tone, piece_fraction):
      shape  - filled piece silhouette (FEAT x FEAT), the same on any square colour
      tone   - share of the silhouette much darker than the square: high for black pieces
    """
    # Lab with colour weighted up: grey/black/white pieces stand out from green or brown
    # squares by colour even where their brightness is similar
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32) * CHROMA_WEIGHT
    dist = np.linalg.norm(lab - square_background_field(lab), axis=2)
    bg = square_background(crop.astype(np.float32))
    mask = (dist > fg_threshold).astype(np.uint8)
    h, w = mask.shape
    e = max(1, int(min(h, w) * EDGE))
    mask[:e, :] = 0
    mask[-e:, :] = 0
    mask[:, :e] = 0
    mask[:, -e:] = 0
    k = int(min(h, w) * CORNER)
    for ys, xs in ((slice(0, k), slice(0, k)), (slice(0, k), slice(w - k, w)),
                   (slice(h - k, h), slice(0, k)), (slice(h - k, h), slice(w - k, w))):
        mask[ys, xs] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    # a white piece on a light square only shows its outline: fill it to get the silhouette
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    def central(c):   # pieces sit in the middle; coordinate labels and glare specks don't
        x, y, bw, bh = cv2.boundingRect(c)
        cx, cy = x + bw / 2, y + bh / 2
        return 0.25 * w < cx < 0.75 * w and 0.2 * h < cy < 0.8 * h
    big = [c for c in contours if cv2.contourArea(c) > 0.01 * h * w and central(c)]
    cv2.drawContours(filled, big, -1, 1, thickness=cv2.FILLED)
    frac = float(filled.mean())
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    bg_gray = float(cv2.cvtColor(np.uint8([[np.clip(bg, 0, 255)]]), cv2.COLOR_BGR2GRAY)[0, 0]) / 255.0
    dark = (gray < 0.5 * bg_gray) & (filled > 0)
    tone = float(dark.sum() / max(filled.sum(), 1))
    shape = cv2.resize(filled.astype(np.float32), (FEAT, FEAT), interpolation=cv2.INTER_AREA).ravel()
    return shape, tone, frac


def iter_squares(warped: np.ndarray):
    """Yield (row, col, crop) with row 0 = top of the image."""
    for r in range(8):
        for c in range(8):
            yield r, c, warped[r * SQ:(r + 1) * SQ, c * SQ:(c + 1) * SQ]


def image_to_square(r: int, c: int, white_bottom: bool) -> int:
    if white_bottom:
        return chess.square(c, 7 - r)
    return chess.square(7 - c, r)


# ---------------------------------------------------------------- classifier

@dataclass
class BoardReader:
    corners: np.ndarray | None = None
    white_bottom: bool = True
    empty_threshold: float = 0.05
    fg_threshold: float = FG_THRESHOLD        # colour distance that counts as "piece", tuned at calibration
    tone_thresholds: dict = field(default_factory=dict)  # per piece type: dark share between white and black
    shapes: np.ndarray | None = None          # (n, FEAT*FEAT) silhouettes seen at calibration
    kinds: list[str] = field(default_factory=list)   # piece type per example: p n b r q k

    @property
    def calibrated(self) -> bool:
        return self.shapes is not None and self.corners is not None

    # -- calibration
    def calibrate(self, frame: np.ndarray, fen: str = chess.STARTING_FEN,
                  white_bottom: bool | None = None, corners=None) -> dict:
        """Learn what each piece looks like from a frame showing a known position."""
        if corners is None:
            corners, _ = find_board(frame)
            if corners is None:
                raise RuntimeError("Board not found. Pass the 4 board corners instead.")
        else:
            corners = refine_corners(frame, corners)
        self.corners = order_corners(corners)
        warped = warp_board(frame, self.corners)
        if white_bottom is None:
            white_bottom = self._guess_white_bottom(warped)
        self.white_bottom = bool(white_bottom)
        board = chess.Board(fen)
        self.fg_threshold = self._best_fg_threshold(warped, board)
        shapes, kinds, empty_fracs, piece_fracs = [], [], [], []
        tones = {(k, col): [] for k in "pnbrqk" for col in (True, False)}
        for r in range(8):
            for c in range(8):
                piece = board.piece_at(image_to_square(r, c, white_bottom))
                for dy, dx in ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)):   # small shifts = cheap augmentation
                    y0, x0 = r * SQ + dy, c * SQ + dx
                    if not (0 <= y0 <= WARP - SQ and 0 <= x0 <= WARP - SQ):
                        continue
                    shape, tone, frac = square_feature(warped[y0:y0 + SQ, x0:x0 + SQ], self.fg_threshold)
                    if piece is None:
                        empty_fracs.append(frac)
                        continue
                    piece_fracs.append(frac)
                    shapes.append(shape)
                    kinds.append(chess.piece_symbol(piece.piece_type))
                    tones[(kinds[-1], piece.color)].append(tone)
        self.empty_threshold = (max(empty_fracs) + min(piece_fracs)) / 2
        self.tone_thresholds = {k: (float(np.median(tones[(k, True)])) + float(np.median(tones[(k, False)]))) / 2
                                for k in "pnbrqk"}
        self.shapes = np.array(shapes, np.float32)
        self.kinds = kinds
        return {"white_bottom": self.white_bottom, "fg_threshold": self.fg_threshold, "empty_threshold": round(self.empty_threshold, 3),
                "max_empty": round(max(empty_fracs), 3), "min_piece": round(min(piece_fracs), 3),
                "colour_thresholds": {k: round(v, 2) for k, v in self.tone_thresholds.items()}}

    def _best_fg_threshold(self, warped: np.ndarray, board: chess.Board) -> float:
        """Pick the piece/background contrast level that best separates empty squares from
        pieces in this camera image (washed-out cameras and pale themes need a lower one)."""
        gaps = {}
        for thr in (12, 16, 20, 25, 30, 38, 46):
            empty, pieces = [], []
            for r, c, crop in iter_squares(warped):
                frac = square_feature(crop, thr)[2]
                (pieces if board.piece_at(image_to_square(r, c, self.white_bottom)) else empty).append(frac)
            gaps[thr] = min(pieces) - max(empty)
        best_gap = max(gaps.values())
        # a higher level ignores more camera noise, so take the highest one that still separates well
        return float(max(t for t, g in gaps.items() if g >= 0.75 * best_gap))

    @staticmethod
    def _guess_white_bottom(warped: np.ndarray) -> bool:
        """In the start position the brighter pieces sit on White's side."""
        def tone(rows):
            return np.mean([square_feature(warped[r * SQ:(r + 1) * SQ, c * SQ:(c + 1) * SQ])[1]
                            for r in rows for c in range(8)])
        return tone((6, 7)) < tone((0, 1))     # tone = dark share, so White's side is lower

    # -- reading
    def read(self, frame: np.ndarray) -> tuple[str, float]:
        """Return (board_fen placement, worst-square confidence 0..1)."""
        assert self.calibrated, "calibrate first"
        warped = warp_board(frame, self.corners)
        board = chess.Board(None)
        worst = 1.0
        kinds = np.array(self.kinds)
        for r, c, crop in iter_squares(warped):
            shape, tone, frac = square_feature(crop, self.fg_threshold)
            if frac < self.empty_threshold:
                continue
            d = np.linalg.norm(self.shapes - shape, axis=1)
            order = np.argsort(d)
            kind = kinds[order[0]]
            other = d[order][kinds[order] != kind]
            other = other[0] if len(other) else d[order[0]] * 2
            worst = min(worst, float(1 - d[order[0]] / (other + 1e-6)))
            symbol = kind.upper() if tone < self.tone_thresholds[kind] else kind
            board.set_piece_at(image_to_square(r, c, self.white_bottom), chess.Piece.from_symbol(symbol))
        return board.board_fen(), worst

    def learn(self, frame: np.ndarray, placement: str, max_examples: int = 2000) -> int:
        """Add examples for squares that were misread, once the game tracker knows the
        true position. Fills gaps the starting position can't show (e.g. a white queen
        on a dark square). Returns how many examples were added."""
        warped = warp_board(frame, self.corners)
        truth = chess.Board(placement + " w - - 0 1")
        kinds = np.array(self.kinds)
        new_shapes, new_kinds = [], []
        for r, c, crop in iter_squares(warped):
            piece = truth.piece_at(image_to_square(r, c, self.white_bottom))
            shape, _, frac = square_feature(crop, self.fg_threshold)
            if piece is None or frac < self.empty_threshold:
                continue
            kind = chess.piece_symbol(piece.piece_type)
            if kinds[np.argmin(np.linalg.norm(self.shapes - shape, axis=1))] != kind:
                new_shapes.append(shape)
                new_kinds.append(kind)
        if new_shapes:
            self.shapes = np.vstack([self.shapes, np.array(new_shapes, np.float32)])[-max_examples:]
            self.kinds = (self.kinds + new_kinds)[-max_examples:]
        return len(new_shapes)

    # -- persistence
    def save(self, path: str) -> None:
        np.savez_compressed(path, corners=self.corners, shapes=self.shapes,
                            meta=json.dumps({"white_bottom": bool(self.white_bottom),
                                             "empty_threshold": self.empty_threshold,
                                             "tone_thresholds": self.tone_thresholds,
                                             "fg_threshold": self.fg_threshold,
                                             "version": CALIBRATION_VERSION,
                                             "kinds": self.kinds}))

    @classmethod
    def load(cls, path: str) -> "BoardReader":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if meta.get("version") != CALIBRATION_VERSION:
            raise RuntimeError(f"{path} was made by an older version. Run calibrate again.")
        return cls(corners=z["corners"], shapes=z["shapes"], kinds=meta["kinds"],
                   white_bottom=meta["white_bottom"], empty_threshold=meta["empty_threshold"],
                   tone_thresholds=meta["tone_thresholds"],
                   fg_threshold=meta.get("fg_threshold", FG_THRESHOLD))
