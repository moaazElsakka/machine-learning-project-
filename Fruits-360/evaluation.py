import joblib
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score
)

from data_preprocessing import load_data


def evaluate_classification_model(predictions, model_name, y_test):

    accuracy = accuracy_score(y_test, predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    print("\n", model_name)
    print("----------------------------")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-Score:", f1)

    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    results_folder = Path("evaluation_results")
    results_folder.mkdir(exist_ok=True)

    with open(results_folder / (model_name.replace(" ", "_") + "_report.txt"), "w") as file:
        file.write(report)

    matrix = confusion_matrix(y_test, predictions)

    np.savetxt(
        results_folder / (model_name.replace(" ", "_") + "_confusion_matrix.csv"),
        matrix,
        delimiter=",",
        fmt="%d"
    )

    print("Classification report and confusion matrix saved.")


def evaluate_kmeans(X_train, y_train, X_test, y_test):

    model = joblib.load("models/kmeans_clustering.pkl")

    # Step 1: find the cluster of every TRAINING image
    train_clusters = model.predict(X_train)

    # Step 2: map each cluster to the most frequent true label inside it
    cluster_to_label = {}

    for cluster in range(model.n_clusters):

        labels_in_cluster = y_train[train_clusters == cluster]

        names, counts = np.unique(labels_in_cluster, return_counts=True)

        cluster_to_label[cluster] = names[np.argmax(counts)]

    # Step 3: find the cluster of every TEST image and replace it by its label
    test_clusters = model.predict(X_test)

    predictions = np.array([cluster_to_label[c] for c in test_clusters])

    print("\nK-Means cluster -> label mapping")
    print("----------------------------")

    for cluster, label in cluster_to_label.items():
        print("Cluster", cluster, "->", label)

    # Accuracy, confusion matrix, precision, recall and F1 (same as the other models)
    evaluate_classification_model(predictions, "K-Means", y_test)

    silhouette = silhouette_score(X_test, test_clusters)
    ari = adjusted_rand_score(y_test, test_clusters)
    nmi = normalized_mutual_info_score(y_test, test_clusters)

    print("Silhouette Score:", silhouette)
    print("Adjusted Rand Index:", ari)
    print("Normalized Mutual Information:", nmi)

    with open(Path("evaluation_results") / "K-Means_mapping_and_scores.txt", "w") as file:

        for cluster, label in cluster_to_label.items():
            file.write("Cluster " + str(cluster) + " -> " + label + "\n")

        file.write("Silhouette Score: " + str(silhouette) + "\n")
        file.write("Adjusted Rand Index: " + str(ari) + "\n")
        file.write("Normalized Mutual Information: " + str(nmi) + "\n")


def evaluate_models():

    X_train, X_val, X_test, y_train, y_val, y_test = load_data()

    models = {
        "Logistic Regression": "logistic_regression.pkl",
        "KNN": "knn_classifier.pkl"
    }

    for model_name, file_name in models.items():

        model_path = Path("models") / file_name

        if not model_path.exists():
            raise FileNotFoundError(
                "Model not found: " + str(model_path)
            )

        model = joblib.load(model_path)

        predictions = model.predict(X_test)

        evaluate_classification_model(predictions, model_name, y_test)

    evaluate_kmeans(X_train, y_train, X_test, y_test)

    print("\nAll models evaluated successfully!")


if __name__ == "__main__":
    evaluate_models()