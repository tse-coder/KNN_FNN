"""Choose the network settings and compare the final models. Never uses the test set."""

from concurrent.futures import ProcessPoolExecutor

from .comparison import compare
from .fnn_search import Scorer, one_at_a_time, random_search
from .fnn_settings import CHOICES
from .grid import WORKERS
from .results import load, save


def run():
    """Search both kinds of network, save the results and return (picks, comparison)."""
    choices, tries, selection, finalists = [], [], [], {}
    knn = next(pick for pick in load("knn_selection") if pick["final"])
    with ProcessPoolExecutor(WORKERS) as pool:
        scorer = Scorer(pool)
        for model in CHOICES:
            stepwise, stepwise_records = one_at_a_time(model, scorer)
            random, random_records = random_search(model, scorer)
            choices += stepwise_records
            tries += random_records
            picks = [{"model": model, "method": method, **scorer.score([candidate])[0]}
                     for method, candidate in (("one_at_a_time", stepwise), ("random", random))]
            # Decided before seeing any result: the highest average F1 wins.
            winner = max(picks, key=lambda pick: pick["f1"])
            selection += [{**pick, "final": pick is winner} for pick in picks]
            finalists[model] = winner
        comparison = compare({"knn": knn, **finalists}, pool)
    save("fnn_choices", choices)
    save("fnn_random", tries)
    save("fnn_selection", selection)
    save("model_comparison", comparison)
    return selection, comparison
