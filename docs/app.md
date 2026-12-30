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
| `app/tabs/` | One file per tab, with one `show_...` function per step |
| `.streamlit/config.toml` | Larger text, for a projector |

## Tabs

The tabs follow the order of the work, and the steps are numbered from 1 to 25 across them. Each
step has a short title, its numbers and a visual. The app is made for a live talk, so explanations
are left out: they are in the other files of this folder. Extra tables are in closed "More" boxes.

### Data: `tabs/preprocessing.py`

| Step | Code it demonstrates |
|---|---|
| 1. Raw data | `load_raw` |
| 2. Cleaning | `tidy_text`, `drop_duplicates` |
| 3. Sample and split | `split_rows` |
| 4. Missing values | `fill_missing` |
| 5. Outliers | `log_transform` (the app calls `np.log1p`, the same formula, on one column) |
| 6. One-hot encoding | `OneHotEncoder` |
| 7. Scaling | `Scaler`, `unit_vector` |
| 8. Final features | `Preprocessor` |

Steps 4 to 7 only use training rows. The method chosen in step 7 is also used in step 8, except
unit vector, which is only a demonstration.

### KNN: `tabs/knn.py`

| Step | What it shows |
|---|---|
| 9. Distance and vote | The brief's 5-point example, with K, distance and voting controls |
| 10. Choose the settings | The validation, K-fold and elbow curves, what each picked, and the F1 of each scaling |
| 11. Final KNN | The chosen settings |
| 12. Predict a person | A validation person, their nearest neighbours and the vote |

### Single Unit: `tabs/fnn.py`

| Step | What it shows |
|---|---|
| 13. From features to a class | Two features, two weights and a bias become a score, an output and a class |
| 14. Activation functions | The curve, formula, strength and weakness of each activation |
| 15. Training | The loss and update formulas, and a real network that trains live |
| 16. Choose the settings | The F1 of every option |
| 17. Final single unit | The chosen settings and the largest weights |
| 18. Extra: a hidden layer | The chosen settings of the larger network |

- Step 15 leaves out one-row batches because they are slow. Step 16 includes their results.
- Step 17 hides features that fewer than 100 training people have. Rare categories can get large
  weights by chance. Set the slider to 0 to see them.

### Evaluation: `tabs/evaluation.py`

| Step | What it shows |
|---|---|
| 19. Check on validation | Each metric worked out from the confusion matrix |
| 20. Test scores | The final scores against the baseline, with their 95% ranges |
| 21. Is one model better? | The 95% range of each F1 difference |

### Errors: `tabs/errors.py`

| Step | What it shows |
|---|---|
| 22. Mistakes | False positives and false negatives of each model |
| 23. Why | Shared mistakes, identical people and close KNN votes |
| 24. Who | High earners found and false alarms, by group |
| 25. Final choice | The chosen model, and one limitation of each |

## Good to know

- The tables come from `results/`. If one is missing, the tab says which command creates it.
- Every score is labelled 5-fold, validation or test. Steps 20 to 25 use the test set.
- Scores are recalculated from the saved counts, so they are only rounded once.
- The seed and split cannot be changed in the app, so a demo always matches the reported results.
- Data and trained models are cached, and a click only redraws the tab it is in.
- pandas is only used to display tables.

## Adding a tab

Create `app/tabs/<name>.py` with a `render()` function, then add it to `TABS` in `app/main.py`.

## Checks

`tests/test_app.py` runs the app without a browser. It checks that the steps
are in order, tries every option in the dropdowns outside the training form, and checks that the KNN
example matches the brief.
