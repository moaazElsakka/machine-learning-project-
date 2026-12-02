import joblib

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from data_preprocessing import load_data


def train_model():

    X_train, X_val, X_test, y_train, y_val, y_test = load_data()

    best_model = None
    best_score = -1
    best_n_init = None

    # n_init = how many times K-Means restarts with different random centers
    n_init_values = [5, 10, 20]

    for n_init in n_init_values:

        model = KMeans(
            n_clusters=len(set(y_train)),
            random_state=42,
            n_init=n_init
        )

        model.fit(X_train)

        # Clustering has no labels, so we choose with the Silhouette score
        score = silhouette_score(X_val, model.predict(X_val))

        print("n_init:", n_init, "| Validation Silhouette:", score)

        if score > best_score:

            best_score = score
            best_model = model
            best_n_init = n_init

    model_folder = Path("models")
    model_folder.mkdir(exist_ok=True)

    joblib.dump(best_model, model_folder / "kmeans_clustering.pkl")

    print("\nK-Means completed!")
    print("Number of clusters:", best_model.n_clusters)
    print("Best n_init:", best_n_init)
    print("Best Validation Silhouette:", best_score)
    print("Model saved successfully.")


if __name__ == "__main__":
    train_model()