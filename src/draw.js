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

  fetch('model/weights.json')
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(r.status))))
    .then((model) => {
      predict = SymbolModel.load(model);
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
    const results = Vision.segment(strokes).map((group) => predict(Vision.normalise(group)));
    reading.value = results.map((r) => pretty[r.symbol] || r.symbol).join('');
    symbols.replaceChildren(...results.map((r) => {
      const item = document.createElement('li');
      item.textContent = `${pretty[r.symbol] || r.symbol}  ${Math.floor(r.confidence * 100)}%`;
      item.classList.toggle('unsure', r.confidence < THRESHOLD);
      return item;
    }));
    // Abstain rather than give a confident-looking answer from an uncertain reading.
    if (results.some((r) => r.confidence < THRESHOLD)) {
      answer.textContent = 'Not sure. Correct the reading or redraw.';
    } else solve();
  }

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

  reading.addEventListener('input', solve);
  document.querySelector('#undo').addEventListener('click', () => { strokes.pop(); paint(); recognise(); });
  document.querySelector('#erase').addEventListener('click', () => { clearTimeout(timer); strokes = []; current = null; paint(); recognise(); });
})();
