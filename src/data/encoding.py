"""One-hot encoding."""

import numpy as np


class OneHotEncoder:
    """Turn each text column into one 0/1 column per category."""

    def fit(self, text):
        self.categories_ = [np.unique(text[:, i]) for i in range(text.shape[1])]
        return self

    def transform(self, text):
        # A category that was not in the training rows matches nothing, so all
        # of its columns are 0.
        return np.hstack([
            (text[:, [i]] == categories).astype(float)
            for i, categories in enumerate(self.categories_)
        ])

    def names(self, columns):
        return [f"{name}={category}"
                for name, categories in zip(columns, self.categories_)
                for category in categories]
