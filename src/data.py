
"""Synthetic image-caption pairs.

Each example is a 16x16 RGB image of one coloured shape (4 shapes x 4
colours = 16 classes) at a random position/size, paired with a templated
caption such as "a small red circle in the top left". Captions vary in
word order and filler words so the text encoder cannot rely on position.
All data are simulated; no pretrained model or real image/text is used.
"""
from __future__ import annotations
import re
import numpy as np

SHAPES = ["circle", "square", "triangle", "cross"]
COLOURS = {"red": (0.85, 0.15, 0.15), "blue": (0.15, 0.3, 0.9),
           "green": (0.15, 0.75, 0.3), "orange": (0.95, 0.55, 0.1)}
COLOUR_NAMES = list(COLOURS)
SIZE = 16
N_CLASSES = len(SHAPES) * len(COLOUR_NAMES)


MAX_DATASET = 100_000


def draw(shape: int, colour: str, cx: float, cy: float, r: float,
         rng: np.random.Generator) -> np.ndarray:
    if shape not in range(len(SHAPES)):
        raise ValueError(f"shape must be in [0, {len(SHAPES)})")
    if colour not in COLOURS:
        raise ValueError(f"colour must be one of {sorted(COLOURS)}")
    if not np.all(np.isfinite([cx, cy, r])) or r <= 0:
        raise ValueError("cx, cy and a positive r must be finite")
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    if shape == 0:
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    elif shape == 1:
        mask = (np.abs(xx - cx) <= r * 0.85) & (np.abs(yy - cy) <= r * 0.85)
    elif shape == 2:
        mask = (yy >= cy - r) & (yy <= cy + r) & \
               (np.abs(xx - cx) <= (yy - (cy - r)) * 0.55)
    else:
        mask = ((np.abs(xx - cx) <= r * 0.35) & (np.abs(yy - cy) <= r)) | \
               ((np.abs(yy - cy) <= r * 0.35) & (np.abs(xx - cx) <= r))
    img = np.ones((SIZE, SIZE, 3), dtype=np.float32)  # white background
    img[mask] = COLOURS[colour]
    img += rng.normal(0, 0.03, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def make_caption(shape: int, colour: str, size_word: str, quadrant: str,
                 rng: np.random.Generator) -> str:
    templates = [
        f"a {size_word} {colour} {SHAPES[shape]} in the {quadrant}",
        f"the image shows a {colour} {SHAPES[shape]} that is {size_word}",
        f"{colour} {SHAPES[shape]} located {quadrant}",
        f"a {colour} {SHAPES[shape]} of {size_word} size on a white background",
    ]
    return templates[int(rng.integers(len(templates)))]


def make_dataset(n: int = 2000, seed: int = 31) -> dict:
    if (not isinstance(n, int) or isinstance(n, bool)
            or not 1 <= n <= MAX_DATASET):
        raise ValueError(f"n must be an integer in [1, {MAX_DATASET}]")
    rng = np.random.default_rng(seed)
    images, captions, labels = [], [], []
    for _ in range(n):
        shape = int(rng.integers(len(SHAPES)))
        colour = COLOUR_NAMES[int(rng.integers(len(COLOUR_NAMES)))]
        cx, cy = rng.uniform(4.5, 11.5, size=2)
        r = float(rng.uniform(2.6, 5.2))
        quadrant = ("top " if cy < 8 else "bottom ") + ("left" if cx < 8 else "right")
        images.append(draw(shape, colour, cx, cy, r, rng))
        captions.append(make_caption(shape, colour,
                                     "small" if r < 3.9 else "large",
                                     quadrant, rng))
        labels.append(shape * len(COLOUR_NAMES) + COLOUR_NAMES.index(colour))
    return {"images": np.array(images), "captions": captions,
            "labels": np.array(labels)}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


class Vocabulary:
    def __init__(self, captions: list[str]):
        if len(captions) > MAX_DATASET or any(
                not isinstance(c, str) or len(c) > 10_000 for c in captions):
            raise ValueError("captions must be bounded strings")
        words = sorted({tok for cap in captions for tok in tokenize(cap)})
        self.word_to_idx = {w: i for i, w in enumerate(words)}

    def __len__(self):
        return len(self.word_to_idx)

    def bow(self, captions: list[str]) -> np.ndarray:
        """L2-normalised bag-of-words vectors."""
        if len(captions) > MAX_DATASET:
            raise ValueError(f"at most {MAX_DATASET} captions")
        out = np.zeros((len(captions), len(self)), dtype=np.float32)
        for i, cap in enumerate(captions):
            for tok in tokenize(cap):
                if tok in self.word_to_idx:
                    out[i, self.word_to_idx[tok]] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        return out / norms


def image_features(images: np.ndarray) -> np.ndarray:
    """8x8 downsampled grayscale + mean shape colour + shape statistics
    (area fraction, bounding-box size/extent, centroid). Dim = 64+3+6.
    Hand-crafted features: a linear projection tower cannot discover
    shape geometry from raw pixels the way a CNN would."""
    try:
        images = np.asarray(images, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("images must be numeric") from exc
    if images.ndim != 4 or images.shape[1:] != (SIZE, SIZE, 3) \
            or images.shape[0] == 0 or images.shape[0] > MAX_DATASET \
            or not np.all(np.isfinite(images)):
        raise ValueError(f"images must be finite with shape "
                         f"(N, {SIZE}, {SIZE}, 3), N <= {MAX_DATASET}")
    gray = images.mean(axis=3)
    n = len(images)
    down = gray.reshape(n, 8, 2, 8, 2).mean(axis=(2, 4)).reshape(n, 64)
    non_white = (images.min(axis=3) < 0.85)  # coloured shape pixels
    colour = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        if non_white[i].any():
            colour[i] = images[i][non_white[i]].mean(axis=0)
    stats = np.zeros((n, 6), dtype=np.float32)
    for i in range(n):
        mask = non_white[i]
        if not mask.any():
            continue
        rows, cols = np.where(mask)
        h = rows.max() - rows.min() + 1
        wdt = cols.max() - cols.min() + 1
        stats[i] = [mask.mean(), h / SIZE, wdt / SIZE,
                    mask.sum() / (h * wdt),          # extent: square~1, circle~0.78, triangle~0.5
                    rows.mean() / SIZE, cols.mean() / SIZE]
    feats = np.hstack([1.0 - down, colour, stats]).astype(np.float32)
    return feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
