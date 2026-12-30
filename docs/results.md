# Final results and error analysis

## How the test set was used

The settings, thresholds and rules were fixed before the test set was scored:

- The models are the K-fold winners saved in `results/`, trained on the 6,000 training rows.
- The main score is F1 at the default threshold with seed 42. Seeds 43 and 44 show the spread.
- Nothing was changed after seeing these scores.

`uv run main.py test` repeats the calculation. It gives the same numbers every time. The code is in
`src/experiments/evaluation.py` and `error_analysis.py`.

## Test scores (2,000 people)

| Model | F1 | 95% range | Accuracy | Precision | Recall |
|---|---|---|---|---|---|
| Always `<=50K` | 0.000 | | 0.761 | 0.000 | 0.000 |
| KNN | 0.651 | 0.612 to 0.685 | 0.841 | 0.683 | 0.622 |
| Single unit | 0.663 | 0.625 to 0.697 | 0.846 | 0.697 | 0.633 |
| Hidden layer | 0.681 | 0.651 to 0.712 | 0.812 | 0.573 | 0.839 |

With tuned thresholds, F1 is 0.669 for KNN, 0.684 for the single unit and 0.679 for the hidden layer.
Across the 3 seeds, the default F1 is 0.655 to 0.665 (single unit) and 0.671 to 0.681 (hidden layer).

The 95% range comes from the bootstrap: draw 2,000 test people with replacement 1,000 times and
keep the middle 95% of the F1 scores.

### Is any model really better?

| Comparison | 95% range of the F1 difference |
|---|---|
| KNN minus single unit | -0.040 to 0.017 |
| KNN minus hidden layer | -0.065 to 0.001 |
| Single unit minus hidden layer | -0.048 to 0.010 |

Every range includes 0, so **this test set does not prove that any model is better on F1**. The
hidden layer has the highest default score, but it uses class weights. Once thresholds are tuned,
the single unit is level with it.

## Error analysis

These numbers use the default thresholds and seed 42.

| Model | False positives | False negatives | Total mistakes |
|---|---|---|---|
| KNN | 138 | 181 | 319 |
| Single unit | 132 | 176 | 308 |
| Hidden layer | 299 | 77 | 376 |

### 1. The classes overlap

- 134 test people have exactly the same features as someone in training. For 39 of them (29%), at
  least one of those identical people is in the other class. No model can get both right.
- All three models are wrong about the same 162 people (8%). Important facts, such as the actual
  job title or city, are not in the data.

### 2. Marriage and education act as shortcuts

- **False alarms:** of the 90 people that all models wrongly call `>50K`, 88 are married and 53
  have a degree.
- **Misses:** among people who are not married, the models find only 32% (single unit) to 47%
  (hidden layer) of the high earners. Among married people they find 68% to 91%.
- KNN finds 80% of the high earners with a degree, but only 42% of those without one.

The models learn what is typical for a group, so they miss people who are not typical.

### 3. KNN is unsure where its neighbours disagree

20% of people get a close vote (30% to 70% for `>50K`). They cause 48% of KNN's mistakes. Its
error rate is 38% on close votes and 10% on clear ones.

### 4. Settings change which mistakes are made

- **Class weights** let the hidden layer miss far fewer high earners (77 against 176 for the single
  unit), at the cost of more than twice as many false alarms.
- **Scaling and K:** on the training folds, KNN's best F1 falls from 0.652 to 0.608 without
  scaling, and to 0.568 with K=1. See [knn.md](knn.md).
- **Linear boundary:** the single unit does about as well as the hidden layer, so its straight
  boundary is not the main cause of its mistakes. The overlap is.

### Differences between men and women

The hidden layer wrongly calls 27% of low-earning men `>50K`, against 8% of low-earning women. In
this data 31% of men and 10% of women earn `>50K`, and the models repeat that pattern. This is one
reason not to use them for decisions about people.

## Limitations

| Model | Main limitation |
|---|---|
| KNN | Every prediction compares the person with all 6,000 training rows, and all 89 features count in the distance even if they are not useful |
| Single unit | One straight boundary, so it cannot learn that two features matter only in combination |
| Hidden layer | Harder to explain, with more settings to choose |

The data is from the 1994 US census, so none of this describes incomes today.

## Conclusion

All three models clearly beat the baseline, and none is proven better than the others. We recommend
the **single unit** for this task: it scores as well as the others within the uncertainty, predicts
quickly, and its weights can be read.
