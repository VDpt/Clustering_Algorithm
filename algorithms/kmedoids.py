from sklearn_extra.cluster import KMedoids
from algorithms.common import load_data, save_labels

def run():
    df, X = load_data()
    # A medoid is an actual observation selected to represent its cluster.
    model = KMedoids(n_clusters=3, random_state=42, method="alternate")
    labels = model.fit_predict(X)
    return save_labels(df, labels, "kmedoids", X)

if __name__ == "__main__":
    run()
