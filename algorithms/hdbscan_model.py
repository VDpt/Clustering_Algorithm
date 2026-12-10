import hdbscan
from algorithms.common import load_data, save_labels

def run():
    df, X = load_data()
    model = hdbscan.HDBSCAN(min_cluster_size=3, min_samples=2)
    labels = model.fit_predict(X)
    return save_labels(df, labels, "hdbscan", X)

if __name__ == "__main__":
    run()
