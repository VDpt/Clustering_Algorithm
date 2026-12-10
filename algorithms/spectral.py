from sklearn.cluster import SpectralClustering
from algorithms.common import load_data, save_labels

def run():
    df, X = load_data()
    model = SpectralClustering(
        n_clusters=3,
        affinity="nearest_neighbors",
        n_neighbors=5,
        assign_labels="kmeans",
        random_state=42,
    )
    labels = model.fit_predict(X)
    return save_labels(df, labels, "spectral", X)

if __name__ == "__main__":
    run()
