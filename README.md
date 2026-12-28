# AI Handwriting Calculator

Draw a sum and a small convolutional network reads it and solves it, entirely in the browser.

**[Live demo](https://abdullahsattorovv.github.io/ai-handwriting-calculator/)**

## Highlights

- CNN (27,952 parameters) with forward and backward passes written in NumPy, no deep-learning framework
- Inference reimplemented in plain JavaScript, with a parity test against Python
- Confidence threshold: the app declines to answer when a symbol is uncertain, and the reading is editable
- Brackets, decimal points, saved history and a view of each network input
- Operator precedence through a small parser (no `eval`)
- No runtime dependencies and no server-side processing

## How it works

strokes → group by horizontal overlap → 28×28 normalisation → CNN → softmax with temperature → parser

## Results

| Test set | Samples | Accuracy | ECE (calibrated) | Coverage at 0.8 | Accuracy when answering |
|---|---|---|---|---|---|
| MNIST test digits | 10,000 | 98.59% | 0.0031 | 97.43% | 99.44% |
| Synthetic operators | 6,000 | 99.95% | 0.0030 | 99.83% | 100.00% |

The operator figures come from generated strokes drawn by the same generator family as the training data, so they overstate accuracy on real handwriting. Whole-expression accuracy with real users has not been measured. See [MODEL_CARD.md](MODEL_CARD.md).

## Rotation robustness (MNIST test)

| Rotation | -30° | -15° | 0° | 15° | 30° |
|---|---|---|---|---|---|
| Accuracy | 84.0% | 96.7% | 98.6% | 95.9% | 76.7% |

Training has no rotation augmentation for digits, so tilted writing is a known weakness.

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
