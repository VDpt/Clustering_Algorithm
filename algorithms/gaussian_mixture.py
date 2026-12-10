from sklearn.mixture import GaussianMixture
from algorithms.common import load_data, save_labels

def run():
    df, X = load_data()
    model = GaussianMixture(n_components=3, random_state=42)
    model.fit(X)
    labels = model.predict(X)
    return save_labels(df, labels, "gaussian_mixture", X)

if __name__ == "__main__":
    run()
