# Dataset: UCI Adult (Census Income)

Source: <https://archive.ics.uci.edu/dataset/2/adult>

**Task:** predict whether a person earns more than $50K a year.
**Positive class:** `>50K`.

The raw files in `data/raw/` are never modified. `adult.data` has 32,561 rows and
`adult.test` has 16,281, so 48,842 in total. We combine them and make our own split.

## Columns

| Column | Type | Meaning |
|---|---|---|
| `age` | number | Age in years |
| `workclass` | text | Type of employer |
| `fnlwgt` | number | How many people the census says this row represents |
| `education` | text | Highest level of education |
| `education-num` | number | The same education level as an ordered number, 1 to 16 |
| `marital-status` | text | Marital status |
| `occupation` | text | Job category |
| `relationship` | text | Role in the household |
| `race` | text | Race, as recorded by the census |
| `sex` | text | Sex, as recorded by the census |
| `capital-gain` | number | Profit from selling assets |
| `capital-loss` | number | Loss from selling assets |
| `hours-per-week` | number | Hours worked per week |
| `native-country` | text | Country of origin |
| `income` | text | Target: `<=50K` or `>50K` |

## Problems in the raw data

| Problem | Evidence |
|---|---|
| Extra spaces | Every value after the first comma starts with a space |
| Two spellings of each label | `adult.test` writes `>50K.` with a dot, `adult.data` writes `>50K` |
| A line that is not data | `adult.test` starts with `\|1x3 Cross validator` |
| Missing values written as `?` | 3,615 rows after cleaning: `workclass` 2,795, `occupation` 2,805, `native-country` 856 |
| Duplicates | 52 rows once both files are combined |
| Extreme values | `capital-gain` is 0 for about 92% of people but reaches 99,999 |
| Class imbalance | 11,681 of 48,790 cleaned rows (24%) are `>50K` |

Exactly 244 raw rows have a `capital-gain` of 99,999. That looks like a recording cap
rather than a real amount, but the source does not confirm it.

## Limits to mention

- The data is from the 1994 census, so it says little about incomes today.
- It contains `race` and `sex`. A model can learn historical inequality from them, so its
  predictions should not be used to make decisions about people.
