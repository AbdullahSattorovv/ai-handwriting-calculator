# Model card

**Task:** classify one handwritten symbol (0-9, +, -, ×, ÷, brackets).

**Architecture:** two 3×3 convolution blocks (8 and 16 filters, ReLU, max-pool), a 64-unit dense layer and a 16-way output. 27,952 parameters.

**Data:** 55,000 MNIST training digits plus 24,000 generated operators. 5,000 MNIST digits and 3,000 generated operators are held out for validation and temperature scaling. Seed 7, 6 epochs.

**Calibration:** fitted temperature 1.0, so the raw network was already close to calibrated on validation data.

| Test set | Samples | Accuracy | ECE (calibrated) | Coverage at 0.8 | Accuracy when answering |
|---|---|---|---|---|---|
| MNIST test digits | 10,000 | 98.59% | 0.0031 | 97.43% | 99.44% |
| Synthetic operators | 6,000 | 99.95% | 0.0030 | 99.83% | 100.00% |

## Limitations

- Operators are synthetic. No real handwritten operator data was used for training or testing.
- MNIST reflects particular writers and styles. Other digit forms (for example a crossed 7) may do worse.
- Symbols that overlap horizontally are merged.
- Single line only. Decimal points are found by a size-and-position rule, not the network.
- A softmax threshold does not reliably reject drawings that are not symbols at all.
- Not for decisions where a wrong reading matters.

## Rotation robustness (MNIST test)

| Rotation | -30° | -15° | 0° | 15° | 30° |
|---|---|---|---|---|---|
| Accuracy | 84.0% | 96.7% | 98.6% | 95.9% | 76.7% |

Training has no rotation augmentation for digits, so tilted writing is a known weakness.
