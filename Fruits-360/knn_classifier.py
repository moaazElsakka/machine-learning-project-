
import joblib

from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

from data_preprocessing import load_data


def train_model():

    X_train, X_val, X_test, y_train, y_val, y_test = load_data()

    best_model = None
    best_accuracy = 0
    best_k = None

    k_values = [3, 5, 7]

    for k in k_values:

        model = KNeighborsClassifier(n_neighbors=k)

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)

        print("K:", k, "| Validation Accuracy:", accuracy)

        if accuracy > best_accuracy:

            best_accuracy = accuracy
            best_model = model
            best_k = k

    model_folder = Path("models")
    model_folder.mkdir(exist_ok=True)

    joblib.dump(best_model, model_folder / "knn_classifier.pkl")

    print("\nKNN completed!")
    print("Number of fruit classes:", len(best_model.classes_))
    print("Best K:", best_k)
    print("Best Validation Accuracy:", best_accuracy)
    print("Model saved successfully.")


if __name__ == "__main__":
    train_model()
