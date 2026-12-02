import cv2
import random
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

DATASET_DIR = Path(__file__).parent / "fruits-360"

IMAGE_SIZE = (100, 100)


CLASSES = ["Apple Red 1", "Banana 1", "Cucumber 6", "Orange 1", "Blueberry 1"]


def remove_background(image):

    # Make an internet photo look like a Fruits-360 photo (fruit on white background)
    image = cv2.resize(image, (200, 200))

    mask = np.zeros(image.shape[:2], np.uint8)
    background_model = np.zeros((1, 65), np.float64)
    fruit_model = np.zeros((1, 65), np.float64)

    
    rectangle = (10, 10, 180, 180)

    cv2.grabCut(image, mask, rectangle, background_model, fruit_model,
                5, cv2.GC_INIT_WITH_RECT)

    is_fruit = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)

    
    if is_fruit.sum() < 0.05 * is_fruit.size:
        return image

    image[~is_fruit] = 255

    return image


def image_to_features(image):


    image = cv2.resize(image, IMAGE_SIZE)


    image = image.astype(np.float32) / 255.0

    
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    
    mask = np.uint8(gray < 0.94) * 255

   
    histogram = cv2.calcHist([hsv], [0, 1], mask, [36, 8], [0, 360, 0, 1.01])

    histogram = histogram.flatten()

    
    histogram = histogram / (histogram.sum() + 1e-6)

    
    histogram = np.sqrt(histogram)

    return histogram


def load_images(folder):

    
    class_paths = {}

    for class_folder in sorted(folder.iterdir()):

        if class_folder.name in CLASSES:
            class_paths[class_folder.name] = sorted(class_folder.glob("*"))

    for class_name in CLASSES:

        if class_name not in class_paths:
            raise ValueError("Folder not found: " + class_name)

    
    smallest = min(len(paths) for paths in class_paths.values())

    random.seed(42)

    features = []
    labels = []

    for class_name, paths in class_paths.items():

        for image_path in random.sample(paths, smallest):

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            features.append(image_to_features(image))

            labels.append(class_name)

    return np.array(features, dtype=np.float32), np.array(labels)


def load_data():

    train_folder = DATASET_DIR / "Training"
    test_folder = DATASET_DIR / "Test"

    if not train_folder.exists() or not test_folder.exists():
        raise FileNotFoundError("Check the Train and Test folders.")

    X_train_all, y_train_all = load_images(train_folder)

    X_test, y_test = load_images(test_folder)

    for class_name in CLASSES:

        train_count = np.sum(y_train_all == class_name)
        test_count = np.sum(y_test == class_name)

        print(class_name, "- Training:", train_count, "| Testing:", test_count)

        if train_count + test_count < 100:
            raise ValueError("Each class needs at least 100 images: " + class_name)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_all,
        y_train_all,
        test_size=0.20,
        random_state=42,
        stratify=y_train_all
    )

    print("\nDataset successfully loaded!")
    print("Number of classes:", len(set(y_train_all)))
    print("Training images:", len(X_train))
    print("Validation images:", len(X_val))
    print("Testing images:", len(X_test))
    print("Number of features:", X_train.shape[1])

    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    load_data()