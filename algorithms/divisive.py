from sklearn.cluster import BisectingKMeans
from algorithms.common import load_data, save_labels

def run():
    df, X = load_data()
    # Top-down example: repeatedly split groups using Bisecting K-Means.
    model = BisectingKMeans(n_clusters=3, random_state=42, n_init=10)
    labels = model.fit_predict(X)
    return save_labels(df, labels, "divisive_bisecting_kmeans", X)

if __name__ == "__main__":
    run()
