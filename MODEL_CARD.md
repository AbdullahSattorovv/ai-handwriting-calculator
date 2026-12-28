# Model card

**Task:** classify one handwritten symbol (0-9, +, -, ×, ÷, brackets).

**Architecture:** two 3×3 convolution blocks (8 and 16 filters, ReLU, max-pool), a 64-unit dense layer and a 16-way output. 27,952 parameters.

**Data:** 55,000 MNIST training digits plus 24,000 generated operators. 5,000 MNIST digits and 3,000 generated operators are held out for validation and temperature scaling. Seed 7, 6 epochs.

**Calibration:** fitted temperature 0.98, so the raw network was already close to calibrated on validation data.

| Test set | Samples | Accuracy | ECE (calibrated) | Coverage at 0.8 | Accuracy when answering |
|---|---|---|---|---|---|
| MNIST test digits | 10,000 | 98.61% | 0.0023 | 97.34% | 99.43% |
| Synthetic operators | 6,000 | 99.88% | 0.0041 | 99.52% | 100.00% |

## Limitations

- Operators are synthetic. No real handwritten operator data was used for training or testing.
- MNIST reflects particular writers and styles. Other digit forms (for example a crossed 7) may do worse.
- Symbols that overlap horizontally are merged.
- Single line only. Decimal points are found by a size-and-position rule. Functions and powers must be typed or tapped.
- A softmax threshold does not reliably reject drawings that are not symbols at all.
- Not for decisions where a wrong reading matters.

## Experiment: tilt augmentation

Accuracy on rotated MNIST test digits, same architecture, seed and epochs.

| Training | -30° | -15° | 0° | 15° | 30° |
|---|---|---|---|---|---|
| No rotation | 84.0% | 96.7% | 98.6% | 95.9% | 76.7% |
| Strong (±12°, ±25° on 4 of 5 samples) | 96.5% | 98.2% | 97.8% | 98.5% | 96.6% |
| **Mild (±15° on 2 of 5 samples), shipped** | 92.8% | 97.8% | 98.6% | 98.2% | 91.1% |

Strong augmentation helps most at 30° but costs upright accuracy. The mild setting was chosen after comparing these test results, so treat its figures as slightly optimistic. Results come from a single seed.
