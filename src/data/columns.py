"""Column names and how each column is used."""

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
    "income",
]
TARGET = "income"
POSITIVE = ">50K"
MISSING = "?"

# Dropped: "education" repeats education-num, and "fnlwgt" is a census weight.
NUMERIC = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
TEXT = ["workclass", "marital-status", "occupation", "relationship", "race",
        "sex", "native-country"]
LOGGED = ["capital-gain", "capital-loss"]


def column(rows, name):
    """Return one column of a row array by name."""
    return rows[:, COLUMNS.index(name)]
