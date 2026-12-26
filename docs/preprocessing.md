# Preprocessing

All of the logic is in `src/data/` and uses NumPy only.

| File | Role |
|---|---|
| `columns.py` | Column names and which ones are numeric, text or logged |
| `loading.py` | Read and clean the raw files |
| `splitting.py` | Sample and split with the same class balance |
| `features.py` | Select features, fill missing values, log transform |
| `encoding.py` | One-hot encoding |
| `scaling.py` | Normalization methods |
| `pipeline.py` | `Preprocessor` and `prepare`, which combine the steps |

## Step 1: load and clean

| Function | What it does |
|---|---|
| `load_raw` | Reads both files without fixing any values. Skips blank lines and the comment line. Stops with an error if a row does not have 15 values. |
| `tidy_text` | Strips spaces and removes the trailing dot from labels. |
| `drop_duplicates` | Keeps the first copy of each fully identical row. |
| `clean` | Runs `tidy_text`, then `drop_duplicates`. |

Text is tidied **before** duplicates are removed. Otherwise `>50K` and `>50K.` would make
two copies of the same person look different.

Duplicates are compared on all 15 columns, including `fnlwgt`. Two people who only share
the same age, job and so on are different people, so they are both kept.

Result: 48,842 rows in, 48,790 rows out.

## Step 2: split, encode and scale

The order matters:

```
clean rows -> sample 10,000 -> split -> fit on train -> transform all three splits
```

`prepare(scaling=...)` runs all of it and returns the `(X, y)` pairs plus the fitted
`Preprocessor`.

### Sample and split

`stratified_split` shuffles the positions of each class separately and cuts each class with
the same fractions, so every split keeps the same class balance. `stratified_sample` reuses it.

| Split | Rows | `>50K` | Share | Used for |
|---|---|---|---|---|
| train | 6,000 | 1,436 | 23.9% | Fitting the preprocessing and the models |
| validation | 2,000 | 479 | 23.9% | Choosing settings |
| test | 2,000 | 479 | 23.9% | The final report, once |

We sample because KNN compares every new row with every training row. The seed is 42, so
the split is the same on every run.

### Fitting on train only

`Preprocessor.fit` learns the categories and the scaling values from the training rows.
`transform` only applies them. Using validation or test rows to learn a mean or a maximum
would leak information about them into training.

### Dropped columns

- `education` holds the same information as `education-num`.
- `fnlwgt` describes the census sampling, not the person.

Without `fnlwgt`, some different people have identical features: 149 validation rows and
134 test rows match at least one training row. They are separate census records, so they are
kept, but KNN will find neighbours at distance 0 for them.

### Missing values

`fill_missing` turns `?` into a category called `Unknown`. This keeps the 7% of rows that
have a gap, and lets a model use the fact that the answer is missing.

### Outliers

`log_transform` applies `log(1 + x)` to `capital-gain` and `capital-loss`. The `+ 1` keeps 0
at 0. It needs `x > -1`, which holds because neither column is ever negative.

It shrinks the distance between large values, but it does not remove the spike at 0.

### One-hot encoding

Each text column becomes one 0/1 column per category seen in training. The 7 text columns
become 84, which with the 5 numeric columns gives **89 features**.

- A category that was not in training gets 0 in all of its columns. This happens once: the
  country Honduras appears in validation but not in train.
- One-hot columns are not scaled, because they are already 0 or 1.
- Two people in different categories differ in two columns, not one. That adds 2 to their
  Manhattan distance and 2 to their squared Euclidean distance.

### Scaling

Every column method is the same formula, `(x - center) / scale`:

| Method | center | scale | Result |
|---|---|---|---|
| `none` | 0 | 1 | Unchanged |
| `zscore` | mean | standard deviation | Mean 0, standard deviation 1 |
| `minmax` | min | max - min | 0 to 1 on train |
| `robust` | median | IQR (75th - 25th percentile) | Median 0 |
| `maxabs` | 0 | max of abs(x) | -1 to 1 on train |
| `decimal` | 0 | smallest power of 10 above max of abs(x) | Between -1 and 1 on train |

- **Zero scale:** the scale is replaced by 1. This happens for robust scaling on both capital
  columns, because most values are 0 and so the IQR is 0.
- **Out of range:** validation and test values can fall outside 0 to 1, because the minimum
  and maximum come from train.
- **Outliers:** z-score is less sensitive to them than min-max, but it is still affected,
  because outliers move both the mean and the standard deviation.
- **Shape:** none of these methods changes the shape of a distribution. Z-score does not make
  data normal. Only the log transform changes the shape.
- **Standard deviation:** this is the population version (divide by n), NumPy's default.

`unit_vector` is different: it divides each **row** by its own length. It does not fix columns
with different scales, so it is shown in the app but is not part of the pipeline.

## Checks

```bash
uv run python -m unittest
```
