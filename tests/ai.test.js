const assert = require('node:assert/strict');
const test = require('node:test');
const Vision = require('../src/vision.js');
const SymbolModel = require('../src/model.js');
const { evaluate } = require('../src/expression.js');
const predict = SymbolModel.load(require('../model/weights.json'));
const fixtures = require('./fixtures/parity.json');

test('JavaScript preprocessing and inference match Python', () => {
  for (const { strokes, image, probabilities } of fixtures) {
    const actual = Vision.normalise(strokes);
    image.forEach((v, i) => assert.ok(Math.abs(v - actual[i]) < 1e-3, `pixel ${i}`));
    const result = predict(actual);
    probabilities.forEach((v, i) => assert.ok(Math.abs(v - result.probabilities[i]) < 1e-3));
  }
});

test('segments and reads a drawn expression', () => {
  const one = [[[40, 40], [40, 140]]];
  const plus = [[[90, 90], [150, 90]], [[120, 60], [120, 120]]];
  const seven = [[[190, 40], [250, 40], [210, 140]]];
  const groups = Vision.segment([...seven, ...plus, ...one]);
  assert.equal(groups.length, 3);
  assert.equal(groups.map((g) => predict(Vision.normalise(g)).symbol).join(''), '1+7');
});

test('keeps the dots of a division sign together', () => {
  const obelus = [[[10, 50], [70, 50]], [[40, 25], [40, 27]], [[40, 73], [40, 75]]];
  assert.equal(Vision.segment(obelus).length, 1);
  assert.equal(predict(Vision.normalise(obelus)).symbol, '/');
});

test('respects operator precedence and unary minus', () => {
  assert.equal(evaluate('2+3×4'), 14);
  assert.equal(evaluate('8÷4÷2'), 1);
  assert.equal(evaluate('−3×−2'), 6);
  assert.equal(evaluate('0.1+0.2'), 0.3);
});

test('evaluates brackets and leading decimals', () => {
  assert.equal(evaluate('(2+3)×4'), 20);
  assert.equal(evaluate('-(1.5+.5)'), -2);
  assert.throws(() => evaluate('(2+3'), /bracket/);
});

test('tells a decimal point from a symbol', () => {
  const one = [[0, 0], [0, 100]];
  const dot = [[30, 98], [31, 99]];
  assert.ok(Vision.isDecimalPoint([dot], [one, dot]));
  assert.ok(!Vision.isDecimalPoint([one], [one, dot]));
});

test('reads drawn brackets', () => {
  const arc = (side) => [Array.from({ length: 12 }, (_, i) => {
    const t = -1.05 + (i * 2.1) / 11;
    return [side * 40 * Math.cos(t), 70 * Math.sin(t)];
  })];
  assert.equal(predict(Vision.normalise(arc(-1))).symbol, '(');
  assert.equal(predict(Vision.normalise(arc(1))).symbol, ')');
});

test('supports scientific operations with correct precedence', () => {
  assert.equal(evaluate('2^3^2'), 512);
  assert.equal(evaluate('-2^2'), -4);
  assert.equal(evaluate('√(16)+50%'), 4.5);
  assert.equal(evaluate('log(1000)+ln(e)'), 4);
  assert.equal(evaluate('sin(π)'), 0);
  for (const bad of ['sqrt(-1)', 'ln(0)', 'constructor', 'toString(1)']) assert.throws(() => evaluate(bad));
});

test('rejects invalid input and division by zero', () => {
  assert.throws(() => evaluate('1/0'), /zero/);
  for (const bad of ['', '2+', '*3', 'alert(1)', '2..5']) assert.throws(() => evaluate(bad));
});
