// Recursive-descent evaluator for scientific expressions. Never uses eval().
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.Expression = factory();
})(globalThis, function () {
  const FUNCTIONS = { sqrt: Math.sqrt, sin: Math.sin, cos: Math.cos, tan: Math.tan, ln: Math.log, log: Math.log10 };
  const CONSTANTS = { pi: Math.PI, e: Math.E };

  // Precedence, low to high: + −, × ÷, unary minus, ^ (right-associative), %.
  // variables: extra names such as { x: 2 }. exact: skip display rounding.
  function evaluate(text, variables = {}, exact = false) {
    const source = text.replace(/\s+/g, '').replace(/×/g, '*').replace(/÷/g, '/').replace(/−/g, '-').replace(/π/g, 'pi').replace(/√/g, 'sqrt');
    const tokens = source.match(/\d+(\.\d+)?|\.\d+|[a-z]+|./g) || [];
    let i = 0;
    const invalid = () => new Error('Incomplete or invalid expression');
    const take = (token) => tokens[i] === token && ++i > 0;

    function group() {
      const value = sum();
      if (!take(')')) throw new Error('Missing closing bracket');
      return value;
    }
    function atom() {
      const token = tokens[i++] || '';
      if (token === '(') return group();
      if (/^\.?\d/.test(token)) return Number(token);
      if (Object.hasOwn(variables, token)) return variables[token];
      if (Object.hasOwn(CONSTANTS, token)) return CONSTANTS[token];
      if (Object.hasOwn(FUNCTIONS, token) && take('(')) return FUNCTIONS[token](group());
      throw invalid();
    }
    function power() {
      let base = atom();
      while (take('%')) base /= 100;
      return take('^') ? base ** unary() : base;
    }
    function unary() {
      return take('-') ? -unary() : power();
    }
    function term() {
      let value = unary();
      for (;;) {
        if (take('*')) value *= unary();
        else if (take('/')) {
          const divisor = unary();
          if (divisor === 0) throw new Error('Cannot divide by zero');
          value /= divisor;
        } else return value;
      }
    }
    function sum() {
      let value = term();
      for (;;) {
        if (take('+')) value += term();
        else if (take('-')) value -= term();
        else return value;
      }
    }

    const value = sum();
    if (i < tokens.length) throw invalid();
    if (!Number.isFinite(value)) throw new Error('Result is undefined or too large');
    if (exact) return value;
    // Round away floating-point noise, including sin(pi).
    return Math.abs(value) < 1e-12 ? 0 : Number(value.toPrecision(12));
  }

  return { evaluate };
});
