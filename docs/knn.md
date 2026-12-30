# K-Nearest Neighbors

## How it predicts

1. **Store** the training rows. KNN has nothing to learn.
2. **Measure** the distance from the new person to every training row.
3. **Rank** the rows from nearest to farthest and keep the first K.
4. **Vote:** the winning class among those K is the prediction.

| File in `src/knn/` | Role |
|---|---|
| `distances.py` | Euclidean and Manhattan distance |
| `voting.py` | Majority and distance-weighted voting |
| `classifier.py` | `KNNClassifier`, which combines them |

## Distances

| Distance | Formula | Pros | Cons |
|---|---|---|---|
| Euclidean | `sqrt(sum((a - b)^2))` | Natural straight-line distance | Squaring lets one large difference dominate |
| Manhattan | `sum(abs(a - b))` | Differences add up evenly, so one outlier matters less | Depends on how the axes are set up |

## Voting

| Voting | Weight of a neighbour | Pros | Cons |
|---|---|---|---|
| Majority | 1 | Simple, and what the brief asks for | A far neighbour counts as much as a close one |
| Weighted | `1 / (distance + 1e-9)` | Closer neighbours count more | One very close but unusual neighbour can decide alone |

The tiny `1e-9` prevents dividing by zero. A neighbour at distance 0 outvotes all others that
are not at distance 0. That matters here, because some people have identical features.

## Tie rules

- **Equal votes:** the nearest neighbour's class wins. With majority voting and two classes this
  only happens when K is even.
- **Equal distances:** the row that comes first in the training data wins. A stable sort does this.

## Small and large K

- **Small K** follows individual people closely, including noise (overfitting).
- **Large K** averages over many people and gives a smoother boundary. If it is too large, the
  bigger class wins almost everywhere (underfitting).

## Speed

Training rows are measured in blocks of 256, because small arrays fit in the CPU's fast cache.
This changes nothing in the results. Neighbours are ranked once for the largest K, and every
smaller K reuses that ranking.

## Choosing the settings

`uv run main.py` tries 160 combinations: 4 scalings x 2 distances x 2 votings x 10 values of K.
The code is in `src/experiments/knn_search.py`, and the full tables are in `results/`.

| Method | How it works | Pros | Cons |
|---|---|---|---|
| Validation set | Highest F1 on the 2,000 validation rows | Fast and simple | Depends on one split, which may be lucky |
| K-fold (5 folds) | Highest F1 averaged over 5 held-out parts of train | Steadier, and shows how much scores vary | About 2.4 times the distance work |
| Elbow | The K where the error curve levels off | Visual, and avoids chasing tiny gains | The bend is not always the best K, or may not exist |

- **K-fold** refits the preprocessing inside each fold, so the held-out part leaks nothing.
- **Elbow** uses the error `1 - F1` averaged over the folds. It draws a line from K=1 to the
  lowest point of the curve and picks the point farthest below that line. If the point is less
  than 0.1 below it (on axes scaled to 0-1), we report that there is no clear bend. The elbow
  only chooses K, so its other settings come from K-fold.
- If two settings have equal F1, the larger K wins, because its boundary is smoother.

### Results

| Method | K | Distance | Voting | Scaling | Validation F1 | K-fold F1 |
|---|---|---|---|---|---|---|
| Validation set | 31 | Manhattan | Weighted | Robust | 0.656 | 0.647 |
| **K-fold (final)** | **11** | **Euclidean** | **Weighted** | **Z-score** | **0.641** | **0.652** |
| Elbow | 5 | Euclidean | Weighted | Z-score | 0.622 | 0.626 |

We decided before running anything that K-fold makes the final choice, because it relies on five
scores instead of one. The test set played no part in this choice.

### What the results show

- **The methods disagree.** Each of the first two picks scores best under the validation that chose
  it, which is what picking a maximum does. That is why a separate test set is needed.
- **The elbow stops too early here.** F1 rises quickly up to K=5 (0.626) but keeps improving until
  K=11 (0.652).
- **Scaling matters most.** The best K-fold F1 is 0.652 with z-score, 0.647 with robust, 0.620 with
  min-max and 0.608 with no scaling.
- **Distance and voting matter little.** The best Euclidean and Manhattan results are 0.652 and
  0.650. The best weighted and majority results are both 0.652 after rounding.
- **The top settings are practically tied.** Their differences are smaller than the spread between
  folds (about 0.01 to 0.02), so K=11 is a sound choice but not a proven winner.
