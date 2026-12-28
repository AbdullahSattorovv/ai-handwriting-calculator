"""Train the symbol CNN with NumPy only (no deep-learning framework).

    python ml/train.py --data path/to/mnist

Writes model/weights.json, model/metrics.json and tests/fixtures/parity.json.
"""
import argparse, base64, gzip, json, pathlib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows

from glyphs import CLASSES, centre, normalise, operator_strokes, operators

ROOT = pathlib.Path(__file__).resolve().parents[1]


def idx(path, offset):
    with gzip.open(path) as f:
        return np.frombuffer(f.read(), np.uint8, offset=offset)


def mnist(folder, prefix):
    x = idx(folder / f"{prefix}-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28) / 255
    return x.astype(np.float32), idx(folder / f"{prefix}-labels-idx1-ubyte.gz", 8).astype(int)


def augment(x, y, rng):
    """Random tilt (digits only), shift and thinning/thickening."""
    out = x.copy()
    bucket = rng.integers(0, 5, len(x))
    for k, angle in enumerate((-15, 0, 0, 0, 15)):
        m = (bucket == k) & (y < 10)  # tilting + far enough would turn it into x
        if angle and m.any():
            out[m] = rotate(x[m], angle)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            m = (rng.integers(0, 9, len(x)) == (dy + 1) * 3 + dx + 1)
            out[m] = np.roll(out[m], (dy, dx), (1, 2))
    gamma = np.exp(rng.uniform(-0.5, 0.5, (len(x), 1, 1))).astype(np.float32)
    return out ** gamma


def init(rng):
    shapes = {"c1": (9, 8), "c2": (72, 16), "f1": (400, 64), "f2": (64, len(CLASSES))}
    p = {}
    for name, (i, o) in shapes.items():
        p[name + "w"] = (rng.standard_normal((i, o)) * np.sqrt(2 / i)).astype(np.float32)
        p[name + "b"] = np.zeros(o, np.float32)
    return p


def patches(x):
    """(N,H,W,C) -> (N,H-2,W-2,9C), ordered (row, col, channel)."""
    v = windows(x, (3, 3), (1, 2)).transpose(0, 1, 2, 4, 5, 3)
    return v.reshape(*v.shape[:3], -1)


def pool(x):
    n, h, w, c = x.shape
    v = x[:, : h // 2 * 2, : w // 2 * 2].reshape(n, h // 2, 2, w // 2, 2, c)
    return v.max((2, 4))


def unpool(grad, x, out):
    """Send each pooled gradient back to the position that held the maximum."""
    n, h, w, c = out.shape
    full = np.zeros_like(x)
    core = x[:, : h * 2, : w * 2]
    mask = core == out.repeat(2, 1).repeat(2, 2)
    full[:, : h * 2, : w * 2] = mask * grad.repeat(2, 1).repeat(2, 2)
    return full


def unpatch(grad, shape):
    out = np.zeros(shape, np.float32)
    g = grad.reshape(*grad.shape[:3], 3, 3, shape[3])
    for i in range(3):
        for j in range(3):
            out[:, i : i + g.shape[1], j : j + g.shape[2]] += g[:, :, :, i, j]
    return out


def forward(p, x):
    x = x[..., None]
    a = patches(x); h1 = np.maximum(a @ p["c1w"] + p["c1b"], 0); m1 = pool(h1)
    b = patches(m1); h2 = np.maximum(b @ p["c2w"] + p["c2b"], 0); m2 = pool(h2)
    f = m2.reshape(len(x), -1)
    h3 = np.maximum(f @ p["f1w"] + p["f1b"], 0)
    return h3 @ p["f2w"] + p["f2b"], (a, h1, m1, b, h2, m2, f, h3)


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def backward(p, z, cache, y):
    a, h1, m1, b, h2, m2, f, h3 = cache
    g = {}
    d = softmax(z); d[np.arange(len(y)), y] -= 1; d /= len(y)
    g["f2w"], g["f2b"] = h3.T @ d, d.sum(0)
    d = (d @ p["f2w"].T) * (h3 > 0)
    g["f1w"], g["f1b"] = f.T @ d, d.sum(0)
    d = unpool((d @ p["f1w"].T).reshape(m2.shape), h2, m2) * (h2 > 0)
    g["c2w"] = b.reshape(-1, b.shape[-1]).T @ d.reshape(-1, d.shape[-1])
    g["c2b"] = d.sum((0, 1, 2))
    d = unpool(unpatch(d @ p["c2w"].T, m1.shape), h1, m1) * (h1 > 0)
    g["c1w"] = a.reshape(-1, a.shape[-1]).T @ d.reshape(-1, d.shape[-1])
    g["c1b"] = d.sum((0, 1, 2))
    return g


def logits(p, x):
    return np.concatenate([forward(p, x[i : i + 500])[0] for i in range(0, len(x), 500)])


def nll(z, y):
    return float(-np.log(softmax(z)[np.arange(len(y)), y] + 1e-12).mean())


def ece(prob, y, bins=15):
    conf, ok = prob.max(1), prob.argmax(1) == y
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(ok[which == k].mean() - conf[which == k].mean()) * (which == k).mean()
                     for k in range(bins) if (which == k).any()))


def rotate(x, degrees):
    """Bilinear rotation about the image centre, for the robustness test."""
    r = np.radians(degrees)
    yy, xx = np.mgrid[0:28, 0:28] - 13.5
    sx = np.clip(np.cos(r) * xx + np.sin(r) * yy + 13.5, 0, 26.999)
    sy = np.clip(-np.sin(r) * xx + np.cos(r) * yy + 13.5, 0, 26.999)
    i, j = sy.astype(int), sx.astype(int)
    fy, fx = sy - i, sx - j
    out = (x[:, i, j] * (1 - fy) * (1 - fx) + x[:, i, j + 1] * (1 - fy) * fx
           + x[:, i + 1, j] * fy * (1 - fx) + x[:, i + 1, j + 1] * fy * fx)
    return out.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    xd, yd = mnist(args.data, "train")
    xt, yt = mnist(args.data, "t10k")
    order = rng.permutation(len(xd))
    fit, val = order[5000:], order[:5000]
    ox, oy = operators(4000, args.seed + 1)
    vx, vy = operators(500, args.seed + 2)
    tx, ty = operators(1000, args.seed + 3)
    x, y = np.concatenate([xd[fit], ox]), np.concatenate([yd[fit], oy])
    xv, yv = np.concatenate([xd[val], vx]), np.concatenate([yd[val], vy])

    p = init(rng)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    s = {k: np.zeros_like(v) for k, v in p.items()}
    step = 0
    for epoch in range(args.epochs):
        lr = 2e-3 * 0.75 ** epoch
        perm = rng.permutation(len(x))
        for i in range(0, len(x), 128):
            j = perm[i : i + 128]
            z, cache = forward(p, augment(x[j], y[j], rng))
            g = backward(p, z, cache, y[j])
            step += 1
            for k in p:  # Adam
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                s[k] = 0.999 * s[k] + 0.001 * g[k] ** 2
                p[k] -= lr * (m[k] / (1 - 0.9**step)) / (np.sqrt(s[k] / (1 - 0.999**step)) + 1e-8)
        acc = (logits(p, xv).argmax(1) == yv).mean()
        print(f"epoch {epoch + 1}: val accuracy {acc:.4f}", flush=True)

    # Temperature scaling: fitted on validation data only.
    zv = logits(p, xv)
    temps = np.linspace(0.5, 3, 251)
    temperature = float(temps[np.argmin([nll(zv / t, yv) for t in temps])])

    metrics = {"seed": args.seed, "epochs": args.epochs, "temperature": round(temperature, 2),
               "parameters": int(sum(v.size for v in p.values()))}
    for name, ex, ey in (("mnist_test", xt, yt), ("synthetic_operator_test", tx, ty)):
        z = logits(p, ex)
        before, after = softmax(z), softmax(z / temperature)
        kept = after.max(1) >= 0.8
        metrics[name] = {
            "n": len(ey),
            "accuracy": round(float((after.argmax(1) == ey).mean()), 4),
            "ece_uncalibrated": round(ece(before, ey), 4),
            "ece_calibrated": round(ece(after, ey), 4),
            "coverage_at_0.8": round(float(kept.mean()), 4),
            "accuracy_at_0.8": round(float((after.argmax(1) == ey)[kept].mean()), 4),
        }

    metrics["rotation_robustness"] = {
        str(angle): round(float((logits(p, rotate(xt, angle)).argmax(1) == yt).mean()), 4)
        for angle in (-30, -15, 0, 15, 30)}

    weights = {k: {"shape": v.shape, "data": base64.b64encode(v.astype("<f4").tobytes()).decode()}
               for k, v in p.items()}
    (ROOT / "model/weights.json").write_text(json.dumps(
        {"classes": CLASSES, "temperature": temperature, "weights": weights}))
    (ROOT / "model/metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    cases = []
    for symbol in CLASSES[10:]:
        strokes = [np.round(s, 4) for s in operator_strokes(symbol, np.random.default_rng(1))]
        img = normalise(strokes).astype(np.float32)
        prob = softmax(logits(p, img[None]) / temperature)[0]
        cases.append({"strokes": [s.tolist() for s in strokes],
                      "image": np.round(img, 5).ravel().tolist(),
                      "probabilities": np.round(prob, 6).tolist()})
    (ROOT / "tests/fixtures").mkdir(exist_ok=True)
    (ROOT / "tests/fixtures/parity.json").write_text(json.dumps(cases))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
