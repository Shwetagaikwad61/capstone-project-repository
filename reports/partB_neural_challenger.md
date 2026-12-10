# Part B, Stage 3 — Neural cancellation challenger

The network uses **34** features from the fitted Stage 2 preprocessor, with hidden layers of 64 and 32 units.

Trainable parameters: **4545** by formula and **4545** by PyTorch. The counts matched.

Training used 7654 fitting orders and 1914 validation orders, batch size 256, Adam, and positive-class weight 14.28.

## Training history

| Epoch | Training loss | Validation AP | Learning rate used |
| ---: | ---: | ---: | ---: |
| 1 | 1.3583 | 0.1503 | 0.001000 |
| 2 | 1.2135 | 0.1737 | 0.001000 |
| 3 | 1.1539 | 0.1813 | 0.001000 |
| 4 | 1.1167 | 0.1938 | 0.001000 |
| 5 | 1.0875 | 0.2045 | 0.001000 |
| 6 | 1.0619 | 0.2167 | 0.001000 |
| 7 | 1.0374 | 0.2180 | 0.001000 |
| 8 | 1.0193 | 0.2280 | 0.001000 |
| 9 | 0.9991 | 0.2280 | 0.001000 |
| 10 | 0.9844 | 0.2225 | 0.001000 |
| 11 | 0.9714 | 0.2252 | 0.001000 |
| 12 | 0.9551 | 0.2213 | 0.000500 |
| 13 | 0.9424 | 0.2249 | 0.000500 |
| 14 | 0.9347 | 0.2250 | 0.000500 |
| 15 | 0.9307 | 0.2229 | 0.000250 |
| 16 | 0.9315 | 0.2228 | 0.000250 |

Early stopping at epoch 16 after 8 epochs without improvement.
Best validation AP: **0.2280** at epoch **8**.

The reloaded checkpoint reproduced the best validation logits within `1e-6`.

## Test comparison

Both models were evaluated on the same test orders. The network threshold was selected by validation cost. The Stage 2 threshold was selected by training out-of-fold cost.

The neural cutoff was **0.64**. Its validation cost was **INR 5775.86 per 1,000 orders**.

| Model | Threshold | Test AP | Precision | Recall | Cost (INR per 1,000) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stage 2 weighted XGBoost | 0.63 | 0.2421 | 0.2022 | 0.4586 | 6045.15 |

## Serving recommendation

I would serve weighted XGBoost. It ranked risky orders better, with test average precision of 0.2421 versus 0.2288 for the neural network. The network caught slightly more cancellations at its chosen cutoff, while XGBoost had slightly higher precision. Both cost INR 6,045.15 per 1,000 test orders under the assignment's cost model. XGBoost also has SHAP explanations that the operations team can use to understand individual flags.
| Neural network | 0.64 | 0.2288 | 0.1958 | 0.4777 | 6045.15 |

## Serving recommendation

I would serve weighted XGBoost. It ranked risky orders better, with test average precision of 0.2421 versus 0.2288 for the neural network. The network caught slightly more cancellations at its chosen cutoff, while XGBoost had slightly higher precision. Both cost INR 6,045.15 per 1,000 test orders under the assignment's cost model. XGBoost also has SHAP explanations that the operations team can use to understand individual flags.
