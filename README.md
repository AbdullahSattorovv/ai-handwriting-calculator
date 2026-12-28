# AI Handwriting Calculator

A scientific calculator that also reads handwriting: a small convolutional network recognises your sum, entirely in the browser.

**[Live demo](https://abdullahsattorovv.github.io/ai-handwriting-calculator/)**

## Highlights

- CNN (27,952 parameters) with forward and backward passes written in NumPy, no deep-learning framework
- Inference reimplemented in plain JavaScript, with a parity test against Python
- Confidence threshold: the app declines to answer when a symbol is uncertain, and the reading is editable
- Human-in-the-loop correction: the top-3 classes per symbol, each one click from the expression
- Explainability: occlusion-sensitivity heatmap over the 28×28 network input ([src/explain.js](src/explain.js))
- Scientific functions, powers, constants, history, light and dark themes
- Operator precedence through a small parser (no `eval`)
- No runtime dependencies and no server-side processing

## Math Lab

Descriptive statistics, normal, binomial and Poisson distributions, numerical derivatives and integrals, and linear systems, each with formula notes. See [the page](https://abdullahsattorovv.github.io/ai-handwriting-calculator/math.html). Numerical results are approximations.

## How it works

strokes → group by horizontal overlap → 28×28 normalisation → CNN → softmax with temperature → parser

## Results

| Test set | Samples | Accuracy | ECE (calibrated) | Coverage at 0.8 | Accuracy when answering |
|---|---|---|---|---|---|
| MNIST test digits | 10,000 | 98.61% | 0.0023 | 97.34% | 99.43% |
| Synthetic operators | 6,000 | 99.88% | 0.0041 | 99.52% | 100.00% |

The operator figures come from generated strokes drawn by the same generator family as the training data, so they overstate accuracy on real handwriting. Whole-expression accuracy with real users has not been measured. See [MODEL_CARD.md](MODEL_CARD.md).

## Experiment: tilt augmentation

Accuracy on rotated MNIST test digits, same architecture, seed and epochs.

| Training | -30° | -15° | 0° | 15° | 30° |
|---|---|---|---|---|---|
| No rotation | 84.0% | 96.7% | 98.6% | 95.9% | 76.7% |
| Strong (±12°, ±25° on 4 of 5 samples) | 96.5% | 98.2% | 97.8% | 98.5% | 96.6% |
| **Mild (±15° on 2 of 5 samples), shipped** | 92.8% | 97.8% | 98.6% | 98.2% | 91.1% |

Strong augmentation helps most at 30° but costs upright accuracy. The mild setting was chosen after comparing these test results, so treat its figures as slightly optimistic. Results come from a single seed.

## Run

```bash
python3 -m http.server 8000   # then open http://localhost:8000
npm test
```

## Retrain

Download the four MNIST `.gz` files (for example from [fgnt/mnist](https://github.com/fgnt/mnist)) into `data/`, then:

```bash
pip install -r requirements.txt
python ml/train.py --data data
```

## Credits

Digit data: MNIST by Yann LeCun, Corinna Cortes and Christopher J.C. Burges.

## License

MIT
