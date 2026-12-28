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
      status.textContent = 'Model ready. Write a sum on one line.';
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
    const results = Vision.segment(strokes).map((group) => {
      if (Vision.isDecimalPoint(group, strokes)) return { symbol: '.', confidence: 1, rule: true };
      const image = Vision.normalise(group);
      return { ...predict(image), image };
    });
    inspect(results);
    reading.value = results.map((r) => pretty[r.symbol] || r.symbol).join('');
    symbols.replaceChildren(...results.map((r) => {
      const item = document.createElement('li');
      item.textContent = `${pretty[r.symbol] || r.symbol}  ${r.rule ? 'rule' : `${Math.floor(r.confidence * 100)}%`}`;
      item.classList.toggle('unsure', r.confidence < THRESHOLD);
      return item;
    }));
    // Abstain rather than give a confident-looking answer from an uncertain reading.
    if (results.some((r) => r.confidence < THRESHOLD)) {
      answer.textContent = 'Not sure. Correct the reading or redraw.';
    } else solve();
  }

  // Show each 28×28 network input with its three most likely classes.
  function inspect(results) {
    document.querySelector('#inspector').replaceChildren(...results.filter((r) => r.image).map((r) => {
      const figure = document.createElement('figure');
      const view = document.createElement('canvas');
      view.width = view.height = 28;
      const pixels = view.getContext('2d').createImageData(28, 28);
      r.image.forEach((v, i) => pixels.data.set([v * 255, v * 255, v * 255, 255], i * 4));
      view.getContext('2d').putImageData(pixels, 0, 0);
      const caption = document.createElement('figcaption');
      caption.textContent = r.probabilities
        .map((p, i) => [p, classes[i]])
        .sort((a, b) => b[0] - a[0])
        .slice(0, 3)
        .map(([p, c]) => `${pretty[c] || c} ${(p * 100).toFixed(1)}%`)
        .join('\n');
      figure.append(view, caption);
      return figure;
    }));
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
  document.querySelector('#undo').addEventListener('click', () => { strokes.pop(); paint(); recognise(); });
  document.querySelector('#erase').addEventListener('click', () => { clearTimeout(timer); strokes = []; current = null; paint(); recognise(); });
})();
