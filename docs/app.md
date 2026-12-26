# Streamlit app

```bash
uv run streamlit run app/main.py
```

The app only displays things. All the logic is in `src/`, so the app and the experiments
run the same code.

| File | Role |
|---|---|
| `app/main.py` | Page setup and the list of tabs. Adds the project root to the import path so `src` can be found. |
| `app/preprocessing.py` | The Data Preprocessing tab, with one `show_...` function per section |

## Data Preprocessing tab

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

- Sections 4 to 7 only use training rows.
- The method chosen in section 7 is also used in section 8. Unit vector is the exception: it
  is only a demonstration, so section 8 shows z-score instead.
- The seed and split cannot be changed in the app, so a demo always matches the reported results.
- `load` is cached with `st.cache_data`, so the files are read once, not on every click.
- pandas is only used to display tables.

## Adding a tab

Create `app/<name>.py` with a `render()` function, then add it to `st.tabs` in `app/main.py`.

## Checks

`tests/test_app.py` runs the app without a browser and tries every option in every dropdown.
