// Connects the Math Lab forms to src/mathlab.js.
(() => {
  const numbers = (text) => text.trim().split(/[\s,;]+/).map(Number);
  const show = (v) => (Array.isArray(v) ? v.map(show).join(', ') : typeof v === 'number' ? String(Number(v.toPrecision(8))) : v);
  const tools = {
    stats: (f) => MathLab.describe(numbers(f.data)),
    normal: (f) => MathLab.normal(+f.x, +f.mu, +f.sigma),
    binomial: (f) => MathLab.binomial(+f.k, +f.n, +f.p),
    poisson: (f) => MathLab.poisson(+f.k, +f.rate),
    calculus: (f) => MathLab.calculus(f.fx, +f.a, +f.b, +f.at),
    linear: (f) => MathLab.linearSystem(f.matrix.trim().split('\n').map(numbers)),
  };
  for (const form of document.querySelectorAll('form[data-tool]')) {
    const output = form.querySelector('output');
    form.addEventListener('submit', (event) => {
      event.preventDefault();
      try {
        const fields = Object.fromEntries(new FormData(form));
        if (Object.values(fields).some((v) => !v.trim())) throw new Error('Fill in every field');
        output.textContent = Object.entries(tools[form.dataset.tool](fields))
          .map(([name, v]) => `${name.replace(/[A-Z]+/g, (c) => ` ${c.toLowerCase()}`)}: ${show(v)}`)
          .join('\n');
      } catch (error) {
        output.textContent = error.message;
      }
    });
  }
})();
