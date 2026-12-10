from sklearn.cluster import AgglomerativeClustering
from algorithms.common import load_data, save_labels

def run():
    df, X = load_data()
    # Bottom-up: begin with individual observations and merge groups.
    model = AgglomerativeClustering(n_clusters=3, linkage="ward")
    labels = model.fit_predict(X)
    return save_labels(df, labels, "agglomerative", X)

if __name__ == "__main__":
    run()
