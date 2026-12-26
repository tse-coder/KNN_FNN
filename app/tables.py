"""Table helper shared by the tabs."""

import pandas as pd

from src import data


def table(rows, columns=data.COLUMNS):
    return pd.DataFrame(rows, columns=columns)
