"""Entry point: run the experiments and save the results in results/."""

from src.experiments import knn_selection


def main():
    print("Choosing the KNN settings (about a minute)...")
    for pick in knn_selection.run():
        print(f"{pick['method']:10} k={pick['k']:<3} {pick['distance']}, {pick['voting']}, "
              f"{pick['scaling']}: validation F1 {pick['validation_f1']:.3f}, "
              f"K-fold F1 {pick['kfold_f1']:.3f}{'  <- final' if pick['final'] else ''}")


if __name__ == "__main__":
    main()
