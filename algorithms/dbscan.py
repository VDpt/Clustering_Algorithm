from sklearn.cluster import DBSCAN
from algorithms.common import load_data, save_labels

def run():
    df, X = load_data()
    # eps and min_samples should be tested for the dataset being studied.
    model = DBSCAN(eps=1.0, min_samples=3)
    labels = model.fit_predict(X)
    return save_labels(df, labels, "dbscan", X)

if __name__ == "__main__":
    run()
