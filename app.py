from pathlib import Path
import html
import re

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image


ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Machine Learning Models", page_icon="🧠", layout="wide")


@st.cache_resource
def load_model(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Saved model not found: {path}")
    return joblib.load(path)


def show_model_error(model_name: str, error: Exception) -> None:
    st.error(f"Could not load or use {model_name}: {error}")
    st.caption("Check that the saved model file exists and that the project dependencies are installed.")


def clean_sms_text(text: str) -> str:

    text = html.unescape(str(text)).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def fruit_features(image_bgr: np.ndarray) -> np.ndarray:
    """Reproduce Fruits-360 image_to_features without importing its training module."""
    image = cv2.resize(image_bgr, (100, 100)).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.uint8(gray < 0.94) * 255
    histogram = cv2.calcHist([hsv], [0, 1], mask, [36, 8], [0, 360, 0, 1.01])
    histogram = histogram.flatten()
    histogram /= histogram.sum() + 1e-6
    return np.sqrt(histogram).astype(np.float32).reshape(1, -1)


def remove_fruit_background(image_bgr: np.ndarray) -> np.ndarray:
    """Reproduce the optional background removal used by predict_image.py."""
    image = cv2.resize(image_bgr, (200, 200))
    mask = np.zeros(image.shape[:2], np.uint8)
    background_model = np.zeros((1, 65), np.float64)
    fruit_model = np.zeros((1, 65), np.float64)
    rectangle = (10, 10, 180, 180)
    cv2.grabCut(image, mask, rectangle, background_model, fruit_model, 5, cv2.GC_INIT_WITH_RECT)
    is_fruit = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    if is_fruit.sum() >= 0.05 * is_fruit.size:
        image[~is_fruit] = 255
    return image


def car_price_tab() -> None:
    st.subheader("Car price prediction")
    st.write("Enter the car details to estimate its selling price.")
    model_choice = st.selectbox("Saved model", ["Linear Regression", "KNN Regressor"], key="car_model")

    c1, c2, c3 = st.columns(3)
    with c1:
        year = st.number_input("Year", min_value=1900, max_value=2100, value=2015, step=1)
        km_driven = st.number_input("Kilometres driven", min_value=0, value=50000, step=1000)
        seats = st.number_input("Seats", min_value=1, max_value=20, value=5, step=1)
        mileage_value = st.number_input("Mileage value", min_value=0.0, value=18.0, step=0.5)
    with c2:
        engine_value = st.number_input("Engine (cc)", min_value=0.0, value=1200.0, step=50.0)
        max_power_value = st.number_input("Max power (bhp)", min_value=0.0, value=80.0, step=5.0)
        torque_value = st.number_input("Torque value", min_value=0.0, value=100.0, step=5.0)
        mileage_unit = st.selectbox("Mileage unit", ["km/kg", "kmpl"])
    with c3:
        fuel = st.selectbox("Fuel", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])
        seller_type = st.selectbox("Seller type", ["Individual", "Dealer", "Trustmark Dealer"])
        transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
        owner = st.selectbox("Owner", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"])

    brand_options = ["Maruti", "Hyundai", "Mahindra", "Tata", "Honda", "Toyota", "Ford", "Renault", "Volkswagen", "Other"]
    brand = st.selectbox("Brand", brand_options)
    if brand == "Other":
        brand = st.text_input("Enter brand", value="Maruti").strip() or "Maruti"

    if st.button("Predict car price", type="primary"):
        model_file = "linear_regression_model.joblib" if model_choice == "Linear Regression" else "knn_regressor_model.joblib"
        try:
            model = load_model(ROOT / "Car_Price" / "notebooks" / model_file)
            row = pd.DataFrame([{
                "name": f"{brand} car", "year": year, "selling_price": 0,
                "km_driven": km_driven, "fuel": fuel, "seller_type": seller_type,
                "transmission": transmission, "owner": owner, "mileage_value": mileage_value,
                "engine_value": engine_value, "max_power_value": max_power_value,
                "torque_value": torque_value, "seats": seats, "brand": brand,
                "mileage_unit": mileage_unit,
            }]).drop(columns=["selling_price"])
            prediction = float(model.predict(row)[0])
            st.success(f"Estimated selling price: {prediction:,.0f}")
            st.caption("Estimate is in the same currency and scale as the project training data.")
        except Exception as exc:
            show_model_error(model_choice, exc)


def sms_tab() -> None:
    st.subheader("SMS spam detection")
    model_choice = st.selectbox("Saved model", ["Logistic Regression", "Linear SVM"], key="sms_model")
    message = st.text_area("Type or paste a message", height=160, placeholder="Your message goes here…")
    if st.button("Check message", type="primary"):
        if not message.strip():
            st.warning("Enter a message first.")
            return
        model_file = "logistic_regression_pipeline.joblib" if model_choice == "Logistic Regression" else "linear_svm_pipeline.joblib"
        try:
            model = load_model(ROOT / "SMS_Spam" / "notebooks" / model_file)
            prediction = model.predict([clean_sms_text(message)])[0]
            label = str(prediction).strip().lower()
            is_spam = label in {"1", "spam", "true"}
            if is_spam:
                st.error("Prediction: Spam")
            else:
                st.success("Prediction: Ham (not spam)")
            st.caption(f"Model output: {prediction}")
        except Exception as exc:
            show_model_error(model_choice, exc)


def fruits_tab() -> None:
    st.subheader("Fruit image classification")
    model_choice = st.selectbox("Saved model", ["KNN", "Logistic Regression", "K-Means"], key="fruit_model")
    uploaded = st.file_uploader("Upload a fruit image", type=["jpg", "jpeg", "png", "bmp"])
    use_background = st.checkbox("Try removing the image background (recommended for photos on busy backgrounds)", value=False)
    if uploaded is None:
        st.info("The fruit classifiers support the five classes used in training: Apple Red 1, Banana 1, Cucumber 6, Orange 1, and Blueberry 1.")
        return

    try:
        pil_image = Image.open(uploaded).convert("RGB")
        st.image(pil_image, caption="Uploaded image", width=280)
        image_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        if use_background:
            image_bgr = remove_fruit_background(image_bgr)
            st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="Image after background processing", width=280)
        features = fruit_features(image_bgr)
        model_files = {"KNN": "knn_classifier.pkl", "Logistic Regression": "logistic_regression.pkl", "K-Means": "kmeans_clustering.pkl"}
        model = load_model(ROOT / "Fruits-360" / "models" / model_files[model_choice])
        if model_choice == "K-Means":
            st.warning("K-Means returns a cluster number and was trained without fruit labels. Its cluster is not a fruit name.")
            st.metric("Predicted cluster", int(model.predict(features)[0]))
        else:
            prediction = model.predict(features)[0]
            st.success(f"Predicted fruit: {prediction}")
            if hasattr(model, "predict_proba"):
                agreement = float(np.max(model.predict_proba(features)[0])) * 100
                st.metric("Model score / neighbor agreement", f"{agreement:.2f}%")
                st.caption("This score is not a guarantee of correctness. The model can only choose among its five trained classes.")
    except Exception as exc:
        show_model_error(model_choice, exc)


st.title("Machine Learning Model Demo")
tabs = st.tabs(["Car Price", "SMS Spam", "Fruits-360"])
with tabs[0]:
    car_price_tab()
with tabs[1]:
    sms_tab()
with tabs[2]:
    fruits_tab()
