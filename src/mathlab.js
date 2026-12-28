// Statistics, probability, calculus and linear algebra. Pure functions, no DOM.
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./expression.js'));
  else root.MathLab = factory(root.Expression);
})(globalThis, function ({ evaluate }) {
  const need = (ok, message) => { if (!ok) throw new Error(message); };

  function describe(data) {
    need(data.length >= 2 && data.every(Number.isFinite), 'Enter at least two numbers');
    const n = data.length;
    const sorted = [...data].sort((a, b) => a - b);
    const mean = data.reduce((a, v) => a + v, 0) / n;
    const squares = data.reduce((a, v) => a + (v - mean) ** 2, 0);
    const median = (sorted[Math.floor((n - 1) / 2)] + sorted[Math.ceil((n - 1) / 2)]) / 2;
    const sd = Math.sqrt(squares / (n - 1));
    return { n, mean, median, min: sorted[0], max: sorted[n - 1], sampleVariance: squares / (n - 1), sampleSD: sd, populationSD: Math.sqrt(squares / n), standardError: sd / Math.sqrt(n) };
  }

  function simpson(f, a, b, steps) {
    const h = (b - a) / steps;
    let total = f(a) + f(b);
    for (let i = 1; i < steps; i++) total += f(a + i * h) * (i % 2 ? 4 : 2);
    return (total * h) / 3;
  }

  function normal(x, mu, sigma) {
    need([x, mu, sigma].every(Number.isFinite) && sigma > 0, 'σ must be positive');
    const z = (x - mu) / sigma;
    const phi = (t) => Math.exp((-t * t) / 2) / Math.sqrt(2 * Math.PI);
    const limit = Math.min(Math.abs(z), 10);
    const half = simpson(phi, 0, limit, 2000);
    return { z, density: phi(z) / sigma, cdf: z < 0 ? 0.5 - half : 0.5 + half };
  }

  // Sum probabilities in log space so large n does not overflow.
  function binomial(k, n, p) {
    need(Number.isInteger(n) && Number.isInteger(k) && n >= 0 && n <= 100000 && k >= 0 && k <= n && p >= 0 && p <= 1, 'Need integers 0 ≤ k ≤ n ≤ 100000 and 0 ≤ p ≤ 1');
    let logChoose = 0;
    let pmf = 0;
    let cdf = 0;
    for (let i = 0; i <= k; i++) {
      if (i > 0) logChoose += Math.log((n - i + 1) / i);
      pmf = Math.exp(logChoose + (i ? i * Math.log(p) : 0) + (n - i ? (n - i) * Math.log1p(-p) : 0));
      cdf += pmf;
    }
    return { pmf, cdf: Math.min(cdf, 1), mean: n * p, variance: n * p * (1 - p) };
  }

  function poisson(k, rate) {
    need(Number.isInteger(k) && k >= 0 && k <= 100000 && rate > 0 && Number.isFinite(rate), 'Need an integer k ≥ 0 and λ > 0');
    let logPmf = -rate;
    let cdf = Math.exp(logPmf);
    for (let i = 1; i <= k; i++) {
      logPmf += Math.log(rate / i);
      cdf += Math.exp(logPmf);
    }
    return { pmf: Math.exp(logPmf), cdf: Math.min(cdf, 1), mean: rate, variance: rate };
  }

  function calculus(expression, a, b, at) {
    need([a, b, at].every(Number.isFinite), 'Enter the limits and the point');
    const f = (x) => evaluate(expression, { x }, true);
    const h = 1e-5 * Math.max(1, Math.abs(at));
    const integral = simpson(f, a, b, 2000);
    // Two resolutions that disagree suggest a singularity or fast oscillation.
    need(Math.abs(integral - simpson(f, a, b, 4000)) <= 1e-6 * Math.max(1, Math.abs(integral)), 'Integral did not converge');
    return { derivative: (f(at + h) - f(at - h)) / (2 * h), integral };
  }

  // Gaussian elimination with partial pivoting on an augmented n×(n+1) matrix.
  function linearSystem(rows) {
    const n = rows.length;
    need(n >= 1 && rows.every((r) => r.length === n + 1 && r.every(Number.isFinite)), 'Each row needs n coefficients and one constant');
    const m = rows.map((r) => [...r]);
    const scale = Math.max(...m.flatMap((r) => r.slice(0, n).map(Math.abs)));
    let determinant = 1;
    for (let c = 0; c < n; c++) {
      let pivot = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(m[r][c]) > Math.abs(m[pivot][c])) pivot = r;
      if (Math.abs(m[pivot][c]) <= scale * 1e-12) return { determinant: 0, solution: 'no unique solution (singular matrix)' };
      if (pivot !== c) { [m[pivot], m[c]] = [m[c], m[pivot]]; determinant *= -1; }
      determinant *= m[c][c];
      for (let r = c + 1; r < n; r++) {
        const factor = m[r][c] / m[c][c];
        for (let k = c; k <= n; k++) m[r][k] -= factor * m[c][k];
      }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) x[r] = (m[r][n] - x.reduce((a, v, k) => a + (k > r ? m[r][k] * v : 0), 0)) / m[r][r];
    return { determinant, solution: x };
  }

  return { describe, normal, binomial, poisson, calculus, linearSystem };
});
