"""Run all eight clustering demonstrations and save a comparison report."""
import pandas as pd

from algorithms import (
    agglomerative, dbscan, divisive, gaussian_mixture,
    hdbscan_model, kmeans, kmedoids, spectral
)
from algorithms.common import RESULTS_DIR, load_data, save_cluster_profiles

ALGORITHMS = [
    ("K-Means", kmeans),
    ("K-Medoids", kmedoids),
    ("Agglomerative", agglomerative),
    ("Divisive (Bisecting K-Means)", divisive),
    ("DBSCAN", dbscan),
    ("HDBSCAN", hdbscan_model),
    ("Gaussian Mixture Model", gaussian_mixture),
    ("Spectral Clustering", spectral),
]


def main():
    df, _ = load_data()
    summaries = []

    for display_name, module in ALGORITHMS:
        print(f"\n{'=' * 60}\nRunning {display_name}\n{'=' * 60}")
        metrics = module.run()
        metrics["algorithm"] = display_name
        summaries.append(metrics)

        result_file = {
            "K-Means": "kmeans_assignments.csv",
            "K-Medoids": "kmedoids_assignments.csv",
            "Agglomerative": "agglomerative_assignments.csv",
            "Divisive (Bisecting K-Means)": "divisive_bisecting_kmeans_assignments.csv",
            "DBSCAN": "dbscan_assignments.csv",
            "HDBSCAN": "hdbscan_assignments.csv",
            "Gaussian Mixture Model": "gaussian_mixture_assignments.csv",
            "Spectral Clustering": "spectral_assignments.csv",
        }[display_name]
        labels = pd.read_csv(RESULTS_DIR / result_file)["cluster"].to_numpy()
        save_cluster_profiles(df, labels, result_file.replace("_assignments.csv", ""))

    comparison = pd.DataFrame(summaries)
    comparison.to_csv(RESULTS_DIR / "algorithm_comparison.csv", index=False)
    print("\nComparison summary:")
    print(comparison.to_string(index=False))
    print(f"\nSaved comparison to: {RESULTS_DIR / 'algorithm_comparison.csv'}")


if __name__ == "__main__":
    main()
