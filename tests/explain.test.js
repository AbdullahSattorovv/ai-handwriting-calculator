const test = require('node:test');
const assert = require('node:assert');
const { occlusion } = require('../src/explain.js');

// A stand-in model whose only evidence is pixel 0.
const predict = (image) => ({ probabilities: [image[0], 1 - image[0]] });

test('occlusion highlights only the patch the model depends on', () => {
  const image = new Float32Array(784);
  image[0] = 1;
  image[783] = 1;
  const map = occlusion(predict, image, 0);
  assert.strictEqual(map[0], 1);
  assert.strictEqual(map[783], 0);
  assert.strictEqual(image[0], 1, 'input must not be modified');
});
