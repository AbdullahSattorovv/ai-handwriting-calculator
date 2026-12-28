// Occlusion sensitivity: blank one patch at a time and record how far the
// probability of the explained class falls. A larger drop means more influence.
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.Explain = factory();
})(globalThis, function () {
  const SIZE = 28;

  function occlusion(predict, image, target, patch = 4) {
    const base = predict(image).probabilities[target];
    const map = new Float32Array(SIZE * SIZE);
    for (let top = 0; top < SIZE; top += patch) {
      for (let left = 0; left < SIZE; left += patch) {
        const masked = Float32Array.from(image);
        const cells = [];
        let ink = false;
        for (let y = top; y < Math.min(top + patch, SIZE); y++) {
          for (let x = left; x < Math.min(left + patch, SIZE); x++) {
            const k = y * SIZE + x;
            ink ||= masked[k] > 0;
            masked[k] = 0;
            cells.push(k);
          }
        }
        if (!ink) continue; // blanking empty pixels changes nothing
        const drop = base - predict(masked).probabilities[target];
        for (const k of cells) map[k] = Math.max(drop, 0);
      }
    }
    return map;
  }

  return { occlusion };
});
