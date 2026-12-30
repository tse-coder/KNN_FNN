"""Entry point: run the experiments and save the results in results/.

uv run main.py        runs both model searches
uv run main.py knn    runs only KNN
uv run main.py fnn    runs only the neural network (needs the KNN results)
uv run main.py test   scores the final models on the test set (needs both)
"""

import argparse
import os

# Several processes run at once, so each one should use a single thread.
# NumPy reads this when it is imported, so it has to come first.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from src.experiments import final_test, fnn_selection, knn_selection  # noqa: E402


def run_knn():
    print("Choosing the KNN settings (under a minute)...")
    for pick in knn_selection.run():
        print(f"{pick['method']:10} k={pick['k']:<3} {pick['distance']}, {pick['voting']}, "
              f"{pick['scaling']}: validation F1 {pick['validation_f1']:.3f}, "
              f"K-fold F1 {pick['kfold_f1']:.3f}{'  <- final' if pick['final'] else ''}")


def run_fnn():
    print("Choosing the network settings (a few minutes)...")
    selection, comparison = fnn_selection.run()
    for pick in selection:
        print(f"{pick['model']:7} {pick['method']:14} K-fold F1 {pick['f1']:.3f}"
              f"{'  <- final' if pick['final'] else ''}")
    print("Validation scores:")
    for row in comparison:
        print(f"{row['model']:7} seed {row['seed']} {row['threshold']:8} F1 {row['f1']:.3f}, "
              f"accuracy {row['accuracy']:.3f}")


def run_test():
    print("Scoring the final models on the test set...")
    for row in final_test.run():
        print(f"{row['model']:7} seed {row['seed']} {row['threshold']:8} F1 {row['f1']:.3f} "
              f"({row['f1_low']:.3f} to {row['f1_high']:.3f}), accuracy {row['accuracy']:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Run the experiments.")
    parser.add_argument("part", nargs="?", choices=("knn", "fnn", "test"), help="run only this part")
    part = parser.parse_args().part
    if part in (None, "knn"):
        run_knn()
    if part in (None, "fnn"):
        run_fnn()
    # The test set is for the finished models, so it is never scored by default.
    if part == "test":
        run_test()


if __name__ == "__main__":
    main()
