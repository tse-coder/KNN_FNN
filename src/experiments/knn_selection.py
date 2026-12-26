"""Choose the KNN settings with three methods. The test set is never used here."""

from src import data

from .elbow import find_elbow
from .folds import average_folds, fold_pairs
from .grid import SETTINGS, score_grid
from .results import save

# Decided before seeing any result: K-fold relies on five scores, not one.
FINAL_METHOD = "kfold"


def best(records):
    """Return the record with the highest F1. If equal, the larger K wins."""
    return max(records, key=lambda record: (record["f1"], record["k"]))


def curve(records, setting):
    """Return the records that match a setting in everything except K."""
    fixed = [name for name in SETTINGS if name != "k"]
    return [r for r in records if all(r[name] == setting[name] for name in fixed)]


def pick_by_elbow(kfold_records):
    """Use the elbow to choose K. The other settings come from K-fold."""
    points = curve(kfold_records, best(kfold_records))
    k = find_elbow([p["k"] for p in points], [1 - p["f1"] for p in points])
    return next((p for p in points if p["k"] == k), None)


def compare_picks(picks, validation, kfold):
    """List each method's pick with its score under both kinds of validation."""
    def f1(records, pick):
        return next(r["f1"] for r in records if all(r[s] == pick[s] for s in SETTINGS))

    return [{"method": method, **{name: pick[name] for name in SETTINGS},
             "validation_f1": f1(validation, pick), "kfold_f1": f1(kfold, pick),
             "final": method == FINAL_METHOD}
            for method, pick in picks.items() if pick]


def run():
    """Run all three methods, save the results and return each method's pick."""
    splits = data.split_rows(data.clean(data.load_raw()))
    train = splits["train"]
    validation, *folds = score_grid([(train, splits["validation"]), *fold_pairs(train)])
    kfold = average_folds(folds, SETTINGS)
    picks = {"validation": best(validation), "kfold": best(kfold),
             "elbow": pick_by_elbow(kfold)}
    selection = compare_picks(picks, validation, kfold)
    save("knn_validation", validation)
    save("knn_kfold", kfold)
    save("knn_selection", selection)
    return selection
