"""Stroke rasterisation, MNIST-style normalisation and synthetic operator glyphs.

`normalise` mirrors src/vision.js. tests/fixtures/parity.json keeps them in step.
"""
import numpy as np

STROKE = 2.5  # pen diameter in pixels once a glyph fits the 20x20 box (close to MNIST)
CLASSES = [*"0123456789", "+", "-", "*", "/", "(", ")"]


def normalise(strokes):
    """Strokes (lists of (x, y)) -> 28x28 image in [0, 1], centred by mass."""
    pts = np.concatenate([np.asarray(s, float) for s in strokes])
    lo, hi = pts.min(0), pts.max(0)
    scale = (20 - STROKE) / max(*(hi - lo), 1e-6)
    offset = 14 - (lo + hi) / 2 * scale
    yy, xx = np.mgrid[0:28, 0:28] + 0.5
    dist = np.full((28, 28), np.inf)
    for stroke in strokes:
        p = np.asarray(stroke, float) * scale + offset
        for a, b in zip(p, p[1:] if len(p) > 1 else p):
            d = b - a
            t = np.clip(((xx - a[0]) * d[0] + (yy - a[1]) * d[1]) / max(d @ d, 1e-9), 0, 1)
            dist = np.minimum(dist, np.hypot(xx - a[0] - t * d[0], yy - a[1] - t * d[1]))
    return centre(np.clip(STROKE / 2 + 0.5 - dist, 0, 1))


def centre(img):
    """Shift by whole pixels so the ink's centre of mass sits mid-image."""
    total = img.sum()
    if total == 0:
        return img
    yy, xx = np.mgrid[0:28, 0:28]
    dy = int(np.floor(13.5 - (img * yy).sum() / total + 0.5))
    dx = int(np.floor(13.5 - (img * xx).sum() / total + 0.5))
    out = np.zeros_like(img)
    ys, xs = np.nonzero(img)
    keep = (ys + dy >= 0) & (ys + dy < 28) & (xs + dx >= 0) & (xs + dx < 28)
    out[ys[keep] + dy, xs[keep] + dx] = img[ys[keep], xs[keep]]
    return out


def operator_strokes(symbol, rng):
    """A randomly distorted, hand-drawn-looking operator."""
    def line(a, b, n=6):
        pts = np.linspace(a, b, n)
        pts[1:-1] += rng.normal(0, 0.025, (n - 2, 2))
        return pts

    j = lambda: rng.uniform(-0.12, 0.12)
    if symbol == "+":
        strokes = [line((-1, j()), (1, j())), line((j(), -1), (j(), 1))]
    elif symbol == "-":
        strokes = [line((-1, j()), (1, j()))]
    elif symbol == "*":
        strokes = [line((-1, -1 + j()), (1, 1 + j())), line((1, -1 + j()), (-1, 1 + j()))]
    elif symbol in "()":
        t = np.linspace(-1, 1, 12) * rng.uniform(0.8, 1.3)
        side = -1 if symbol == "(" else 1
        x = side * (np.cos(t) - np.cos(t).mean()) * rng.uniform(0.5, 1.0)
        arc = np.stack([x, np.sin(t) / np.sin(t).max()], 1)
        strokes = [arc + rng.normal(0, 0.012, arc.shape)]
    elif rng.random() < 0.5:  # "/" drawn as a slash
        strokes = [line((-rng.uniform(0.35, 0.8), 1), (rng.uniform(0.35, 0.8), -1))]
    else:  # obelus: bar with a dot above and below
        h = rng.uniform(0.5, 0.95)
        strokes = [line((-1, j()), (1, j()))]
        for y in (-h, h):
            x = j()
            strokes.append(np.array([(x, y), (x + rng.uniform(-0.06, 0.06), y + 0.05)]))
    angle = rng.normal(0, 0.10)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    stretch = rng.uniform(0.75, 1.25, 2)
    return [(s * stretch) @ rot.T for s in strokes]


def operators(per_class, seed):
    rng = np.random.default_rng(seed)
    x = [normalise(operator_strokes(s, rng)) for s in CLASSES[10:] for _ in range(per_class)]
    y = np.repeat(np.arange(10, len(CLASSES)), per_class)
    return np.array(x, np.float32), y
