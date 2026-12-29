# AI Handwriting Calculator

A scientific calculator that reads handwritten expressions in the browser.

**[Live demo](https://abdullahsattorovv.github.io/ai-handwriting-calculator/)** · [Math Lab](https://abdullahsattorovv.github.io/ai-handwriting-calculator/math.html) · [Model card](MODEL_CARD.md)

- CNN (27,952 parameters) trained from scratch in NumPy
- JavaScript inference with a parity test against Python
- Declines to answer when a symbol is uncertain

## Results

| Test set | Accuracy | ECE |
|---|---|---|
| MNIST digits (10,000) | 98.61% | 0.0023 |
| Synthetic operators (6,000) | 99.88% | 0.0041 |

Operator results come from the same generator family as the training data and overstate real-world accuracy. Whole-expression accuracy with real users is unmeasured.

## Run

```bash
python3 -m http.server 8000
npm test
```

To retrain, put the MNIST files in `data/`, then:

```bash
pip install -r requirements.txt
python ml/train.py --data data
```

MIT License. Digit data: MNIST (LeCun, Cortes, Burges).
