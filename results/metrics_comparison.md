# Model Comparison Results

## Summary Metrics

| Model | Accuracy | Macro F1 | Weighted F1 | Ordinal MAE (lower=better) |
|:---|---:|---:|---:|---:|
| Fine-Tuned bert-base-uncased | 0.6543 | 0.6074 | 0.6560 | 0.3957 |
| Public (nlptown 5-star BERT) | 0.6500 | 0.6082 | 0.6481 | 0.4229 |

## Why These Metrics Are Representative
- **Macro F1:** Weights all 5 sentiment tiers equally (`1/5` each), preventing high scores on dominant classes (`Very Positive`, `Very Negative`) from masking weak performance on middle tiers (`Somewhat Negative`, `Neutral`, `Somewhat Positive`).
- **Weighted F1:** Weights each tier's F1 by its test-set support, reflecting aggregate performance on an imbalanced review distribution.
- **Ordinal MAE:** Accounts for ordered tier distance (`0` to `4`), penalizing large tier jumps more than single-tier boundary errors.
