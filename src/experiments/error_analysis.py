"""Describe the mistakes in results/test_predictions.csv. It changes no model."""

import numpy as np

from src import data
from src.metrics import confusion_matrix

from .final_test import finalists
from .fold_data import matrices

MODELS = ("knn", "single", "hidden")
GROUPS = {
    "marital status": lambda p: "married" if p["marital-status"] == "Married-civ-spouse"
    else "not married",
    "education": lambda p: "degree" if p["education-num"] >= 13 else "no degree",
    "capital gain": lambda p: "has gain" if p["capital-gain"] > 0 else "no gain",
    "sex": lambda p: p["sex"].lower(),
}


def actual_labels(people):
    return np.array([int(person["income"] == data.POSITIVE) for person in people])


def predicted_labels(people, model):
    return np.array([person[f"{model}_predicted"] for person in people])


def by_group(people, model):
    """Return the error counts and rates of one model for each group of people."""
    actual, predicted = actual_labels(people), predicted_labels(people, model)
    records = []
    for group, name_of in GROUPS.items():
        names = np.array([name_of(person) for person in people])
        for name in np.unique(names):
            inside = names == name
            counts = confusion_matrix(actual[inside], predicted[inside])
            positive, negative = counts["tp"] + counts["fn"], counts["fp"] + counts["tn"]
            records.append({
                "group": group, "value": str(name), "people": int(inside.sum()),
                "share_positive": positive / int(inside.sum()),
                "missed": counts["fn"], "false_alarms": counts["fp"],
                "recall": counts["tp"] / positive if positive else 0.0,
                "false_alarm_rate": counts["fp"] / negative if negative else 0.0})
    return records


def shared_mistakes(people):
    """Count people by how many of the models got them wrong."""
    actual = actual_labels(people)
    wrong = sum((predicted_labels(people, model) != actual).astype(int) for model in MODELS)
    return {count: int(np.sum(wrong == count)) for count in range(len(MODELS) + 1)}


def knn_vote_strength(people):
    """Return KNN's (people, mistakes) for close votes and for clear votes."""
    share = np.array([person["knn_output"] for person in people])
    wrong = predicted_labels(people, "knn") != actual_labels(people)
    close = np.abs(share - 0.5) <= 0.2
    return {name: (int(mask.sum()), int(wrong[mask].sum()))
            for name, mask in (("close", close), ("clear", ~close))}


def identical_people():
    """Compare test people with training people who have exactly the same features.

    Returns (test people with a twin, those whose twins include the other class).
    No model can get both classes right for the same features.
    """
    pick = finalists()["knn"]
    X, y, X_test, y_test = matrices("test", pick["scaling"])
    labels = {}
    for row, label in zip(X, y):
        labels.setdefault(row.tobytes(), set()).add(int(label))
    twins = [(labels[row.tobytes()], int(label)) for row, label in zip(X_test, y_test)
             if row.tobytes() in labels]
    return len(twins), sum(1 - label in seen for seen, label in twins)
