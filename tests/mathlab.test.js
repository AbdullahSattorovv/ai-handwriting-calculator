const assert = require('node:assert/strict');
const test = require('node:test');
const M = require('../src/mathlab.js');
const close = (a, b, tolerance = 1e-6) => assert.ok(Math.abs(a - b) < tolerance, `${a} ≠ ${b}`);

test('descriptive statistics', () => {
  const r = M.describe([2, 4, 4, 4, 5, 5, 7, 9]);
  close(r.mean, 5); close(r.median, 4.5); close(r.populationSD, 2); close(r.sampleVariance, 32 / 7);
});

test('probability distributions', () => {
  close(M.normal(1.96, 0, 1).cdf, 0.9750021);
  close(M.binomial(3, 10, 0.5).pmf, 120 / 1024);
  close(M.binomial(3, 10, 0.5).cdf, 176 / 1024);
  close(M.binomial(10, 10, 1).pmf, 1);
  close(M.poisson(2, 3).pmf, 4.5 * Math.exp(-3));
  assert.throws(() => M.binomial(11, 10, 0.5));
});

test('calculus', () => {
  const r = M.calculus('x^2', 0, 3, 2);
  close(r.derivative, 4); close(r.integral, 9);
  assert.throws(() => M.calculus('1/x', -1, 2, 1));
});

test('linear systems', () => {
  const r = M.linearSystem([[2, 1, 5], [1, 3, 10]]);
  close(r.determinant, 5); close(r.solution[0], 1); close(r.solution[1], 3);
  assert.match(M.linearSystem([[1, 2, 3], [2, 4, 6]]).solution, /singular/);
});
