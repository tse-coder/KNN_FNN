# KNN and FNN from scratch

Two binary classifiers built with Python and NumPy.

## Run

```bash
uv run main.py                     # choose the settings, saved in results/ (about 4 minutes)
uv run main.py test                # score the final models on the test set
uv run streamlit run app/main.py   # the demo app
uv run python -m unittest          # the checks
```

## Data

[UCI Adult (Census Income)](https://archive.ics.uci.edu/dataset/2/adult): 48,842 people from the
1994 US census. The task is to predict whether income is above $50K. The files in `data/raw/` are
unmodified; `adult.names` describes the columns.

## Documentation

See [docs/](docs/README.md) for how everything works and why.
