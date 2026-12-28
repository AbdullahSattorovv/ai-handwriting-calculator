// Forward pass of the CNN trained in ml/train.py, with no ML library.
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.SymbolModel = factory();
})(globalThis, function () {
  function decode({ data }) {
    const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    return Float32Array.from({ length: bytes.length / 4 }, (_, i) => view.getFloat32(i * 4, true));
  }

  // 3×3 convolution + ReLU. Tensors are flat, ordered (row, column, channel).
  function conv(input, size, channels, w, b) {
    const out = size - 2;
    const filters = b.length;
    const result = new Float32Array(out * out * filters);
    for (let r = 0; r < out; r++) {
      for (let c = 0; c < out; c++) {
        const base = (r * out + c) * filters;
        for (let f = 0; f < filters; f++) result[base + f] = b[f];
        let row = 0;
        for (let i = 0; i < 3; i++) {
          for (let j = 0; j < 3; j++) {
            for (let k = 0; k < channels; k++, row++) {
              const v = input[((r + i) * size + c + j) * channels + k];
              if (v === 0) continue;
              for (let f = 0; f < filters; f++) result[base + f] += v * w[row * filters + f];
            }
          }
        }
        for (let f = 0; f < filters; f++) result[base + f] = Math.max(result[base + f], 0);
      }
    }
    return result;
  }

  function pool(input, size, channels) {
    const out = Math.floor(size / 2);
    const result = new Float32Array(out * out * channels);
    for (let r = 0; r < out * 2; r++) {
      for (let c = 0; c < out * 2; c++) {
        for (let k = 0; k < channels; k++) {
          const to = (Math.floor(r / 2) * out + Math.floor(c / 2)) * channels + k;
          result[to] = Math.max(result[to], input[(r * size + c) * channels + k]);
        }
      }
    }
    return result;
  }

  function dense(input, w, b) {
    return Array.from(b, (bias, o) => input.reduce((sum, v, i) => sum + v * w[i * b.length + o], bias));
  }

  function load({ classes, temperature, weights }) {
    const w = Object.fromEntries(Object.entries(weights).map(([k, v]) => [k, decode(v)]));
    return function predict(image) {
      let x = pool(conv(image, 28, 1, w.c1w, w.c1b), 26, 8);
      x = pool(conv(x, 13, 8, w.c2w, w.c2b), 11, 16);
      const hidden = dense(x, w.f1w, w.f1b).map((v) => Math.max(v, 0));
      const z = dense(hidden, w.f2w, w.f2b).map((v) => v / temperature);
      const top = Math.max(...z);
      const exp = z.map((v) => Math.exp(v - top));
      const sum = exp.reduce((a, v) => a + v, 0);
      const probabilities = exp.map((v) => v / sum);
      const confidence = Math.max(...probabilities);
      return { symbol: classes[probabilities.indexOf(confidence)], confidence, probabilities };
    };
  }

  return { load };
});
