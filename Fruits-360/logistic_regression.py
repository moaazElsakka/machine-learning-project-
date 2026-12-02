
import numpy as np
import joblib

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from data_preprocessing import load_data


def train_model():

    X_train, X_val, X_test, y_train, y_val, y_test = load_data()

    best_model = None
    best_accuracy = 0
    best_C = None

    C_values = [0.1, 1, 10]

    for C in C_values:

        model = LogisticRegression(
            C=C,
            max_iter=1000,
            random_state=42
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)

        print("C:", C, "| Validation Accuracy:", accuracy)

        if accuracy > best_accuracy:

            best_accuracy = accuracy
            best_model = model
            best_C = C

    X_final = np.concatenate((X_train, X_val))
    y_final = np.concatenate((y_train, y_val))

    best_model.fit(X_final, y_final)

    model_folder = Path("models")
    model_folder.mkdir(exist_ok=True)

    joblib.dump(best_model, model_folder / "logistic_regression.pkl")

    print("\nLogistic Regression completed!")
    print("Number of fruit classes:", len(best_model.classes_))
    print("Best C:", best_C)
    print("Best Validation Accuracy:", best_accuracy)
    print("Model saved successfully.")


if __name__ == "__main__":
    train_model()
