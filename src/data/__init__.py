"""Load the dataset, split it, and scale features.

Rows stay as a 2-D NumPy array of strings until the features are encoded, so
every step can be inspected. See docs/preprocessing.md for the reasoning.
"""

from .columns import (COLUMNS, LOGGED, MISSING, NUMERIC, POSITIVE, TARGET, TEXT,
                      column)
from .encoding import OneHotEncoder
from .features import fill_missing, log_transform, numeric_features, text_features
from .loading import clean, cleaned_rows, drop_duplicates, load_raw, tidy_text
from .pipeline import Preprocessor, prepare
from .scaling import SCALINGS, Scaler, power_of_ten, unit_vector
from .splitting import (SAMPLE_SIZE, SEED, SPLIT, labels, split_rows,
                        stratified_sample, stratified_split)
