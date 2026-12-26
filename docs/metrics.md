# Metrics

The code is in `src/metrics.py`. The positive class is `>50K`.

## Confusion matrix

| | Predicted `>50K` | Predicted `<=50K` |
|---|---|---|
| **Actually `>50K`** | TP: found | FN: missed |
| **Actually `<=50K`** | FP: false alarm | TN: correctly left out |

## Scores

| Score | Formula | Question it answers | Pros | Cons |
|---|---|---|---|---|
| Accuracy | `(TP + TN) / all` | How often is the model right? | Easy to explain | Misleading when one class is much larger |
| Precision | `TP / (TP + FP)` | When it says `>50K`, is it right? | Shows false alarms | Ignores the people it missed |
| Recall | `TP / (TP + FN)` | How many `>50K` people did it find? | Shows misses | Predicting `>50K` for everyone scores 100% |
| F1 | `2TP / (2TP + FP + FN)` | Are precision and recall both good? | One number that balances both | Ignores TN |
| Macro F1 | Average of both classes' F1 | Is it good on both classes? | Small class counts equally | Hides which class is weak |

**We choose settings by F1.** About 76% of people earn `<=50K`, so always guessing that scores
about 76% accuracy while finding nobody. Its F1 is 0, which shows how useless it is.

When a score would divide by zero, for example precision when nobody is predicted `>50K`,
it is reported as 0.
