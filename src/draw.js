// Drawing pad: capture strokes, recognise each symbol, evaluate the result.
(() => {
  const THRESHOLD = 0.8;
  const canvas = document.querySelector('#pad');
  const ctx = canvas.getContext('2d');
  const reading = document.querySelector('#reading');
  const answer = document.querySelector('#answer');
  const symbols = document.querySelector('#symbols');
  const status = document.querySelector('#status');
  const pretty = { '*': '×', '/': '÷', '-': '−' };
  let strokes = [];
  let current = null;
  let timer;
  let predict;
  let classes;

  fetch('model/weights.json')
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(r.status))))
    .then((model) => {
      predict = SymbolModel.load(model);
      classes = model.classes;
      recognise();
    })
    .catch(() => {
      status.textContent = 'Could not load the model. Serve the folder over HTTP (see README).';
    });

  function paint() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = getComputedStyle(canvas).color;
    ctx.lineWidth = 9;
    ctx.lineCap = ctx.lineJoin = 'round';
    for (const stroke of strokes) {
      ctx.beginPath();
      ctx.moveTo(...stroke[0]);
      for (const point of stroke) ctx.lineTo(...point);
      ctx.stroke();
    }
  }

  function solve() {
    try {
      answer.textContent = reading.value ? `= ${Expression.evaluate(reading.value)}` : '';
    } catch (error) {
      answer.textContent = error.message;
    }
  }

  function recognise() {
    if (!predict) return;
    const started = performance.now();
    const results = Vision.segment(strokes).map((group) => {
      if (Vision.isDecimalPoint(group, strokes)) return { symbol: '.', confidence: 1, rule: true };
      const image = Vision.normalise(group);
      return { ...predict(image), image };
    });
    const elapsed = performance.now() - started;
    status.textContent = results.length
      ? `${results.length} symbol${results.length > 1 ? 's' : ''} read on this device in ${elapsed.toFixed(0)} ms`
      : 'Model ready. Write a sum on one line.';
    render(results);
  }

  const name = (symbol) => pretty[symbol] || symbol;

  // Rebuild the reading and the per-symbol analysis; also used after a correction.
  function render(results) {
    reading.value = results.map((r) => name(r.symbol)).join('');
    symbols.replaceChildren(...results.map((r) => card(r, results)));
    // Abstain rather than give a confident-looking answer from an uncertain reading.
    if (results.some((r) => r.confidence < THRESHOLD)) {
      answer.textContent = 'Not sure. Pick the right symbol below, or redraw.';
    } else solve();
  }

  const element = (tag, props) => Object.assign(document.createElement(tag), props);

  function paintInput(view, image, heat) {
    const context = view.getContext('2d');
    const pixels = context.createImageData(28, 28);
    const peak = heat ? Math.max(...heat) : 0;
    image.forEach((v, i) => {
      const h = peak ? heat[i] / peak : 0;
      const g = v * 255;
      pixels.data.set([g + (255 - g) * h, g * (1 - 0.5 * h), g * (1 - h), 255], i * 4);
    });
    context.putImageData(pixels, 0, 0);
  }

  function card(r, results) {
    const item = element('li', { className: r.confidence < THRESHOLD ? 'unsure' : '' });
    const source = r.rule ? 'rule' : r.corrected ? 'your pick' : `${Math.floor(r.confidence * 100)}%`;
    item.append(element('strong', { textContent: name(r.symbol) }), element('span', { textContent: source }));
    if (!r.image) return item;

    const view = element('canvas', { width: 28, height: 28 });
    view.setAttribute('aria-label', 'Network input');
    paintInput(view, r.image);
    const choices = element('div', { className: 'choices' });
    r.probabilities
      .map((p, i) => [p, classes[i]])
      .sort((a, b) => b[0] - a[0])
      .slice(0, 3)
      .forEach(([p, c]) => {
        const choice = element('button', { type: 'button', textContent: `${name(c)}  ${(p * 100).toFixed(1)}%` });
        choice.style.setProperty('--p', `${p * 100}%`);
        choice.setAttribute('aria-pressed', String(c === r.symbol));
        choice.addEventListener('click', () => {
          Object.assign(r, { symbol: c, confidence: 1, corrected: true });
          render(results);
        });
        choices.append(choice);
      });
    const why = element('button', { type: 'button', className: 'why', textContent: 'Why?' });
    why.addEventListener('click', () => {
      paintInput(view, r.image, Explain.occlusion(predict, r.image, classes.indexOf(r.symbol)));
      why.textContent = 'Red = key';
    });
    item.append(view, choices, why);
    return item;
  }

  const list = document.querySelector('#history');
  let history = [];
  try { history = JSON.parse(localStorage.getItem('history')) || []; } catch { /* storage unavailable */ }
  function showHistory() {
    list.replaceChildren(...history.map((line) => Object.assign(document.createElement('li'), { textContent: line })));
  }
  document.querySelector('#save').addEventListener('click', () => {
    if (!answer.textContent.startsWith('=')) return;
    history = [`${reading.value} ${answer.textContent}`, ...history].slice(0, 5);
    try { localStorage.setItem('history', JSON.stringify(history)); } catch { /* keep in memory */ }
    showHistory();
  });
  showHistory();

  const position = (e) => {
    const box = canvas.getBoundingClientRect();
    return [(e.clientX - box.left) * (canvas.width / box.width), (e.clientY - box.top) * (canvas.height / box.height)];
  };

  canvas.addEventListener('pointerdown', (e) => {
    if (current || e.button !== 0) return;
    clearTimeout(timer);
    canvas.setPointerCapture(e.pointerId);
    current = { id: e.pointerId, points: [position(e)] };
    strokes.push(current.points);
    paint();
  });
  canvas.addEventListener('pointermove', (e) => {
    if (current?.id !== e.pointerId) return;
    current.points.push(position(e));
    paint();
  });
  const end = (e) => {
    if (current?.id !== e.pointerId) return;
    current = null;
    timer = setTimeout(recognise, 500);
  };
  canvas.addEventListener('pointerup', end);
  canvas.addEventListener('pointercancel', end);

  // A hand edit makes the confidence tags stale.
  const edited = () => { symbols.replaceChildren(); solve(); };
  reading.addEventListener('input', edited);
  reading.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') document.querySelector('#save').click();
  });
  // Keypad edits the same expression, at the cursor.
  document.querySelector('#keys').addEventListener('click', (e) => {
    const key = e.target.closest('button');
    if (!key) return;
    const { selectionStart: start, selectionEnd: end } = reading;
    if (key.dataset.insert) reading.setRangeText(key.dataset.insert, start, end, 'end');
    else if (key.id === 'backspace') reading.setRangeText('', start === end ? Math.max(start - 1, 0) : start, end, 'end');
    else if (key.id === 'clear') reading.value = '';
    else return document.querySelector('#save').click();
    edited();
  });
  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === 'z' && e.target !== reading) {
      e.preventDefault();
      document.querySelector('#undo').click();
    }
  });
  matchMedia('(prefers-color-scheme: light)').addEventListener('change', paint);
  document.querySelector('#undo').addEventListener('click', () => { strokes.pop(); paint(); recognise(); });
  document.querySelector('#erase').addEventListener('click', () => { clearTimeout(timer); strokes = []; current = null; paint(); recognise(); });
})();
