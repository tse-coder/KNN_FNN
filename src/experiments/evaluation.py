"""Score the final models: first on the validation set, then once on the test set."""

from dataclasses import replace
from itertools import combinations

import numpy as np

from src import data
from src.fnn import FNNClassifier
from src.knn import KNNClassifier
from src.metrics import always_negative, confusion_matrix, scores

from .fnn_search import from_record
from .folds import ALL_FOLDS, matrices, worker_pool
from .results import load, load_final, save

SEEDS = (42, 43, 44)
MAIN_SEED = SEEDS[0]
RESAMPLES = 1000


def evaluate_validation():
    """Score the final models with default and tuned thresholds, and save the scores.

    KNN has no randomness, so it needs only one seed.
    """
    runs = [(model, settings, seed) for model, settings in final_settings().items()
            for seed in (SEEDS if model != "knn" else (MAIN_SEED,))]
    with worker_pool() as pool:
        jobs = [[pool.submit(held_out_output, *run, part) for part in (*ALL_FOLDS, "validation")]
                for run in runs]
        outputs = [[job.result() for job in run_jobs] for run_jobs in jobs]

    records = []
    for (model, settings, seed), (*folds, (actual, output)) in zip(runs, outputs):
        # The folds only contain training rows, so validation stays unseen.
        tuned = best_threshold(*(np.concatenate(values) for values in zip(*folds)))
        for name, threshold in (("default", build_model(model, settings, seed)[1]),
                                ("tuned", tuned)):
            predicted = (output >= threshold).astype(int)
            records.append({"model": model, "seed": seed, "threshold": name,
                            "threshold_value": threshold, **scores(actual, predicted),
                            **confusion_matrix(actual, predicted)})
    save("validation_scores", records)
    return records


def evaluate_test():
    """Score the final models on the test set. Nothing may be chosen from the result.

    The settings and tuned thresholds are read from results/, where they were
    saved before the test set was used.
    """
    settings, records, main_predictions = final_settings(), [], {}
    people = data.split_rows(data.cleaned_rows())["test"]
    table = [dict(zip(data.COLUMNS, map(str, person))) for person in people]

    for row in load("validation_scores"):
        model, seed = row["model"], row["seed"]
        actual, output = held_out_output(model, settings[model], seed, "test")
        predicted = (output >= row["threshold_value"]).astype(int)
        records.append(score_with_interval(actual, predicted, model=model, seed=seed,
                                           threshold=row["threshold"]))
        if seed == MAIN_SEED and row["threshold"] == "default":
            main_predictions[model] = predicted
            for person, value, label in zip(table, output, predicted):
                person[f"{model}_output"] = float(value)
                person[f"{model}_predicted"] = int(label)
    records.append(score_with_interval(actual, always_negative(actual), model="baseline",
                                       seed=MAIN_SEED, threshold="default"))

    differences = []
    for first, second in combinations(main_predictions, 2):
        low, high = f1_difference(actual, main_predictions[first], main_predictions[second])
        differences.append({"first": first, "second": second, "low": low, "high": high})
    save("test_scores", records)
    save("test_differences", differences)
    save("test_predictions", table)
    return records


# --- Final models -----------------------------------------------------------

def final_settings():
    """Return the chosen settings of each model."""
    return {"knn": load_final("knn_selection"),
            "single": load_final("fnn_selection", model="single"),
            "hidden": load_final("fnn_selection", model="hidden")}


def build_model(model, settings, seed):
    """Return an untrained classifier and its default threshold."""
    if model == "knn":
        return KNNClassifier(settings["k"], settings["distance"], settings["voting"]), 0.5
    network = FNNClassifier(replace(from_record(settings).settings, seed=seed))
    return network, network.threshold


def held_out_output(model, settings, seed, part):
    """Train on one part's training rows and return (labels, outputs) for the rest."""
    X, y, X_held, y_held = matrices(part, settings["scaling"])
    return y_held, build_model(model, settings, seed)[0].fit(X, y).output(X_held)


def best_threshold(actual, output):
    """Return the threshold with the highest F1 among the 99 percentiles of output."""
    candidates = np.unique(np.quantile(output, np.linspace(0.01, 0.99, 99)))
    f1 = [scores(actual, (output >= t).astype(int))["f1"] for t in candidates]
    return float(candidates[int(np.argmax(f1))])


# --- Bootstrap: how much would a score change with different people? --------

def score_with_interval(actual, predicted, **names):
    low, high = f1_interval(actual, predicted)
    return {**names, **scores(actual, predicted), "f1_low": low, "f1_high": high,
            **confusion_matrix(actual, predicted)}


def f1_interval(actual, predicted):
    """Return the range that holds the middle 95% of resampled F1 scores."""
    low, high = np.percentile(resampled_f1(actual, [predicted]), [2.5, 97.5])
    return float(low), float(high)


def f1_difference(actual, first, second):
    """Return the 95% range of F1(first) - F1(second) on the same people."""
    f1 = resampled_f1(actual, [first, second])
    low, high = np.percentile(f1[:, 0] - f1[:, 1], [2.5, 97.5])
    return float(low), float(high)


def resampled_f1(actual, predictions):
    """Return one row per resample with the F1 of each prediction on the same people."""
    rng = np.random.default_rng(MAIN_SEED)
    rows = (rng.integers(0, len(actual), len(actual)) for _ in range(RESAMPLES))
    return np.array([[scores(actual[i], predicted[i])["f1"] for predicted in predictions]
                     for i in rows])
