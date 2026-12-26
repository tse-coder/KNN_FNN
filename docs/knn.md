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
