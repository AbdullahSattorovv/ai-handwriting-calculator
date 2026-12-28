# AI Handwriting Calculator

Draw a sum and a small convolutional network reads it and solves it, entirely in the browser.

**[Live demo](https://abdullahsattorovv.github.io/ai-handwriting-calculator/)**

## Highlights

- CNN (27,822 parameters) with forward and backward passes written in NumPy, no deep-learning framework
- Inference reimplemented in plain JavaScript, with a parity test against Python
- Confidence threshold: the app declines to answer when a symbol is uncertain, and the reading is editable
- Operator precedence through a small parser (no `eval`)
- No runtime dependencies and no server-side processing

## How it works

strokes → group by horizontal overlap → 28×28 normalisation → CNN → softmax with temperature → parser

## Results

| Test set | Samples | Accuracy | ECE (calibrated) | Coverage at 0.8 | Accuracy when answering |
|---|---|---|---|---|---|
| MNIST test digits | 10,000 | 98.61% | 0.0034 | 96.92% | 99.45% |
| Synthetic operators | 4,000 | 99.95% | 0.0055 | 99.75% | 100.00% |

The operator figures come from generated strokes drawn by the same generator family as the training data, so they overstate accuracy on real handwriting. Whole-expression accuracy with real users has not been measured. See [MODEL_CARD.md](MODEL_CARD.md).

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
