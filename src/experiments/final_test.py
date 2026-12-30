"""Score the finished models on the test set. Nothing may be chosen from these results.

The models and tuned thresholds are read from results/, where they were saved
before the test set was used.
"""

from itertools import combinations

from src import data
from src.metrics import always_negative, confusion_matrix, scores

from .comparison import held_out_output
from .results import load, save
from .uncertainty import f1_difference, f1_interval

MAIN_SEED = 42


def finalists():
    knn = next(pick for pick in load("knn_selection") if pick["final"])
    networks = {pick["model"]: pick for pick in load("fnn_selection") if pick["final"]}
    return {"knn": knn, **networks}


def score_record(actual, predicted, **names):
    low, high = f1_interval(actual, predicted)
    return {**names, **scores(actual, predicted), "f1_low": low, "f1_high": high,
            **confusion_matrix(actual, predicted)}


def run():
    """Save the test scores, the differences between models and every prediction."""
    picks, records, main_predictions = finalists(), [], {}
    people = data.split_rows(data.cleaned_rows())["test"]
    table = [dict(zip(data.COLUMNS, map(str, person))) for person in people]

    for row in load("model_comparison"):
        kind, seed = row["model"], row["seed"]
        actual, output = held_out_output(kind, picks[kind], seed, "test")
        predicted = (output >= row["threshold_value"]).astype(int)
        records.append(score_record(actual, predicted, model=kind, seed=seed,
                                    threshold=row["threshold"]))
        if seed == MAIN_SEED and row["threshold"] == "default":
            main_predictions[kind] = predicted
            for person, value, label in zip(table, output, predicted):
                person[f"{kind}_output"] = float(value)
                person[f"{kind}_predicted"] = int(label)
    records.append(score_record(actual, always_negative(actual), model="baseline",
                                seed=MAIN_SEED, threshold="default"))

    differences = []
    for first, second in combinations(main_predictions, 2):
        low, high = f1_difference(actual, main_predictions[first], main_predictions[second])
        differences.append({"first": first, "second": second, "low": low, "high": high})
    save("test_scores", records)
    save("test_differences", differences)
    save("test_predictions", table)
    return records
