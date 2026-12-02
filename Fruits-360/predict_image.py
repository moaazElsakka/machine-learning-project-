import cv2
import joblib
import numpy as np
from pathlib import Path

from data_preprocessing import remove_background, image_to_features


def predict_image():

    model_path = Path("models/knn_classifier.pkl")

    if not model_path.exists():
        raise FileNotFoundError("KNN model not found!")

    model = joblib.load(model_path)

    image_path = input("Enter image path: ").strip().strip('"')

    image = cv2.imread(image_path)

    if image is None:
        print("Error: Could not read the image.")
        return

    
    image = remove_background(image)


    cv2.imwrite("what_the_model_sees.jpg", image)

    
    features = image_to_features(image).reshape(1, -1)

    prediction = model.predict(features)

    print("\nPrediction Result")
    print("----------------------------")
    print("Predicted Fruit:", prediction[0])

    probabilities = model.predict_proba(features)
    confidence = np.max(probabilities) * 100

    print("Neighbor Agreement:", round(confidence, 2), "%")


if __name__ == "__main__":
    predict_image()