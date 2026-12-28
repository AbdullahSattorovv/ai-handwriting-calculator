// Recursive-descent evaluator with operator precedence. Never uses eval().
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.Expression = factory();
})(globalThis, function () {
  function evaluate(text) {
    const source = text.replace(/\s+/g, '').replace(/×/g, '*').replace(/÷/g, '/').replace(/−/g, '-');
    const tokens = source.match(/\d+(\.\d+)?|\.\d+|[-+*/()]|./g) || [];
    let i = 0;

    function factor() {
      const token = tokens[i++];
      if (token === '-') return -factor();
      if (token === '(') {
        const inner = sum();
        if (tokens[i++] !== ')') throw new Error('Missing closing bracket');
        return inner;
      }
      if (!/^\.?\d/.test(token || '')) throw new Error('Incomplete or invalid expression');
      return Number(token);
    }
    function term() {
      let value = factor();
      while (tokens[i] === '*' || tokens[i] === '/') {
        const op = tokens[i++];
        const right = factor();
        if (op === '/' && right === 0) throw new Error('Cannot divide by zero');
        value = op === '*' ? value * right : value / right;
      }
      return value;
    }
    function sum() {
      let value = term();
      while (tokens[i] === '+' || tokens[i] === '-') {
        value = tokens[i++] === '+' ? value + term() : value - term();
      }
      return value;
    }
    const value = sum();
    if (i < tokens.length) throw new Error('Incomplete or invalid expression');
    if (!Number.isFinite(value)) throw new Error('Number is too large');
    return Number(value.toPrecision(12));
  }

  return { evaluate };
});
