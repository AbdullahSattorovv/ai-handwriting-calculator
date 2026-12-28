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

test('rejects invalid input and division by zero', () => {
  assert.throws(() => evaluate('1/0'), /zero/);
  for (const bad of ['', '2+', '*3', 'alert(1)', '2..5']) assert.throws(() => evaluate(bad));
});
