// Turns pen strokes into model inputs. normalise() mirrors ml/glyphs.py.
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.Vision = factory();
})(globalThis, function () {
  const STROKE = 2.5;

  function bounds(strokes) {
    const points = strokes.flat();
    const xs = points.map((p) => p[0]);
    const ys = points.map((p) => p[1]);
    return { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
  }

  // Strokes that overlap horizontally belong to one symbol (+, ×, ÷, 4, 5).
  function segment(strokes) {
    const groups = [];
    const boxed = strokes.filter((s) => s.length).map((s) => ({ stroke: s, box: bounds([s]) }));
    for (const { stroke, box } of boxed.sort((a, b) => a.box.x0 - b.box.x0)) {
      const last = groups[groups.length - 1];
      if (last) {
        const overlap = Math.min(last.x1, box.x1) - Math.max(last.x0, box.x0);
        const narrower = Math.min(last.x1 - last.x0, box.x1 - box.x0);
        if (overlap >= 0 && overlap >= 0.3 * narrower) {
          last.strokes.push(stroke);
          last.x1 = Math.max(last.x1, box.x1);
          continue;
        }
      }
      groups.push({ x0: box.x0, x1: box.x1, strokes: [stroke] });
    }
    return groups.map((g) => g.strokes);
  }

  // A tiny mark in the lower half of the line is a decimal point.
  function isDecimalPoint(group, strokes) {
    const g = bounds(group);
    const line = bounds(strokes);
    const height = line.y1 - line.y0;
    return Math.max(g.x1 - g.x0, g.y1 - g.y0) < 0.18 * height && (g.y0 + g.y1) / 2 > line.y0 + height / 2;
  }

  // Strokes -> 28×28 image, 20×20 glyph box, centred by mass (as in MNIST).
  function normalise(strokes) {
    const { x0, x1, y0, y1 } = bounds(strokes);
    const scale = (20 - STROKE) / Math.max(x1 - x0, y1 - y0, 1e-6);
    const ox = 14 - ((x0 + x1) / 2) * scale;
    const oy = 14 - ((y0 + y1) / 2) * scale;
    const image = new Float32Array(784);
    for (const stroke of strokes) {
      const p = stroke.map(([x, y]) => [x * scale + ox, y * scale + oy]);
      for (let i = 0; i < Math.max(p.length - 1, 1); i++) {
        const [ax, ay] = p[i];
        const [bx, by] = p[i + 1] || p[i];
        const dx = bx - ax;
        const dy = by - ay;
        const length = Math.max(dx * dx + dy * dy, 1e-9);
        for (let k = 0; k < 784; k++) {
          const x = (k % 28) + 0.5;
          const y = Math.floor(k / 28) + 0.5;
          const t = Math.min(1, Math.max(0, ((x - ax) * dx + (y - ay) * dy) / length));
          const ink = STROKE / 2 + 0.5 - Math.hypot(x - ax - t * dx, y - ay - t * dy);
          if (ink > image[k]) image[k] = Math.min(ink, 1);
        }
      }
    }
    return centre(image);
  }

  function centre(image) {
    let total = 0;
    let mx = 0;
    let my = 0;
    image.forEach((v, k) => {
      total += v;
      mx += v * (k % 28);
      my += v * Math.floor(k / 28);
    });
    if (!total) return image;
    const dx = Math.floor(13.5 - mx / total + 0.5);
    const dy = Math.floor(13.5 - my / total + 0.5);
    const out = new Float32Array(784);
    image.forEach((v, k) => {
      const x = (k % 28) + dx;
      const y = Math.floor(k / 28) + dy;
      if (v && x >= 0 && x < 28 && y >= 0 && y < 28) out[y * 28 + x] = v;
    });
    return out;
  }

  return { segment, normalise, isDecimalPoint };
});
