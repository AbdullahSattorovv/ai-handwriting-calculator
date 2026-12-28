# Model card

**Task:** classify one handwritten symbol (0-9, +, -, ×, ÷).

**Architecture:** two 3×3 convolution blocks (8 and 16 filters, ReLU, max-pool), a 64-unit dense layer and a 14-way output. 27,822 parameters.

**Data:** 55,000 MNIST training digits plus 16,000 generated operators. 5,000 MNIST digits and 2,000 generated operators are held out for validation and temperature scaling. Seed 7, 6 epochs.

**Calibration:** fitted temperature 0.99, so the raw network was already close to calibrated on validation data.

| Test set | Samples | Accuracy | ECE (calibrated) | Coverage at 0.8 | Accuracy when answering |
|---|---|---|---|---|---|
| MNIST test digits | 10,000 | 98.61% | 0.0034 | 96.92% | 99.45% |
| Synthetic operators | 4,000 | 99.95% | 0.0055 | 99.75% | 100.00% |

## Limitations

- Operators are synthetic. No real handwritten operator data was used for training or testing.
- MNIST reflects particular writers and styles. Other digit forms (for example a crossed 7) may do worse.
- Symbols that overlap horizontally are merged.
- Single line only, with no handwritten decimals or brackets (decimals can be typed).
- A softmax threshold does not reliably reject drawings that are not symbols at all.
- Not for decisions where a wrong reading matters.
