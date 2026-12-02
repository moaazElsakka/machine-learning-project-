from pathlib import Path
from evaluation import evaluate_models


def main():
    print("Fruit Image Classification Project")
    print("==================================")

    print("\nChecking saved models...")

    model_files = [
        "logistic_regression.pkl",
        "knn_classifier.pkl",
        "kmeans_clustering.pkl"
    ]

    for file_name in model_files:
        model_path = Path("models") / file_name

        if not model_path.exists():
            raise FileNotFoundError(
                "Model not found: " + str(model_path)
            )

        print(file_name, "found successfully.")

    print("\nStarting Model Evaluation...")

    evaluate_models()

    print("\nProject completed successfully!")


if __name__ == "__main__":
    main()
