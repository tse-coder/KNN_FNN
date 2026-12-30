# Streamlit app

```bash
uv run streamlit run app/main.py
```

The app only displays things. All the logic is in `src/`, so the app and the experiments run the
same code.

| File | Role |
|---|---|
| `app/main.py` | Page setup and the list of tabs. Adds the project root to the import path so `src` can be found. |
| `app/charts.py` | All charts |
| `app/shared.py` | Model names, tables and cached data used by more than one tab |
| `app/tabs/` | One file per tab, with one `show_...` function per section |

## Tabs

### Data Preprocessing: `tabs/preprocessing.py`

| Section | Code it demonstrates |
|---|---|
| 1. Raw data | `load_raw` |
| 2. Cleaning | `tidy_text`, `drop_duplicates` |
| 3. Sample and split | `split_rows` |
| 4. Missing values | `fill_missing` |
| 5. Outliers | `log_transform` (the app calls `np.log1p`, the same formula, on one column) |
| 6. One-hot encoding | `OneHotEncoder` |
| 7. Normalization | `Scaler`, `unit_vector` |
| 8. Final result | `Preprocessor` |

Sections 4 to 7 only use training rows. The method chosen in section 7 is also used in section 8,
except unit vector, which is only a demonstration.

### KNN: `tabs/knn.py`

| Section | What it shows |
|---|---|
| 1. How KNN works | The brief's 5-point example, with K, distance and voting controls |
| 2. Predict a person | A validation person, their nearest neighbours and the vote |
| 3. Choosing K | The validation, K-fold and elbow curves, and what each method chose |
| 4. Best model | Final settings, confusion matrix and scores against the baseline |

### Neural Network: `tabs/fnn.py`

| Section | What it shows |
|---|---|
| 1. One unit by hand | Two features, two weights and a bias become a score, an output and a class |
| 2. Activation functions | The curve, formula, pros and cons of each activation |
| 3. Watch it learn | Trains a real network and plots loss and validation F1 per epoch |
| 4. Comparing the options | The F1 of every option, and what each search found |
| 5. What the single unit learned | The largest weights of the final single unit |
| 6. Best models | KNN, single unit and hidden layer side by side |

- Section 3 leaves out one-row batches because they are slow. Section 4 includes their results.
- Section 5 hides features that fewer than 100 training people have. Rare categories can get large
  weights by chance. Set the slider to 0 to see them.

### Results: `tabs/results.py`

| Section | What it shows |
|---|---|
| 1. Final test scores | Scores with their 95% ranges, and the differences between models |
| 2. Error analysis | Mistakes by type, why they happen, who is misjudged, and the people themselves |

## Good to know

- The tables come from `results/`. If one is missing, the tab says which command creates it.
- Only the Results tab shows test scores. The other tabs show validation scores.
- The seed and split cannot be changed in the app, so a demo always matches the reported results.
- Data and trained models are cached, and a click only redraws the tab it is in.
- pandas is only used to display tables.

## Adding a tab

Create `app/tabs/<name>.py` with a `render()` function, then add it to the list in `app/main.py`.

## Checks

`tests/test_app.py` runs the app without a browser. It tries every option in the dropdowns outside
the training form, and checks that the KNN example matches the brief.
