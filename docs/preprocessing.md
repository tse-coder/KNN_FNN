# Preprocessing

All of the logic is in `src/data.py` and uses NumPy only.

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
