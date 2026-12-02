
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Fraud Detection Engine",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Machine Learning Fraud Detection Engine")
st.write("Upload transaction data to identify potentially fraudulent transactions.")

st.sidebar.header("Model Selection")

model_name = st.sidebar.selectbox(
    "Choose Machine Learning Model",
    ["Logistic Regression", "Random Forest"]
)

model_files = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Random Forest": "models/random_forest.pkl"
}

@st.cache_resource
def load_model(path):
    return joblib.load(path)

try:
    model = load_model(model_files[model_name])
    st.sidebar.success("Model loaded successfully!")
except FileNotFoundError:
    st.error("Model file not found. Please run train.py first.")
    st.stop()

st.subheader("Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Upload a CSV file containing transaction features",
    type=["csv"]
)

if uploaded_file is not None:

    uploaded_data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data")
    st.dataframe(uploaded_data.head())

    # Remove target column if it exists
    X_input = uploaded_data.drop(
        columns=["Class"],
        errors="ignore"
    )

    # Check required columns
    required_columns = list(model.feature_names_in_)

    missing_columns = [
        col for col in required_columns
        if col not in X_input.columns
    ]

    extra_columns = [
        col for col in X_input.columns
        if col not in required_columns
    ]

    if missing_columns or extra_columns:

        st.error("The uploaded CSV does not match the model features.")

        if missing_columns:
            st.write("Missing columns:", missing_columns)

        if extra_columns:
            st.write("Unexpected columns:", extra_columns)

    else:

        X_input = X_input[required_columns]

        if not all(
            pd.api.types.is_numeric_dtype(X_input[col])
            for col in X_input.columns
        ):
            st.error("All transaction features must be numeric.")

        elif st.button("Detect Fraud"):

            predictions = model.predict(X_input)

            probabilities = model.predict_proba(X_input)[:, 1]

            results = uploaded_data.copy()

            results["Fraud_Prediction"] = predictions
            results["Fraud_Probability"] = probabilities

            results["Transaction_Status"] = [
                "Fraudulent" if value == 1 else "Genuine"
                for value in predictions
            ]

            fraud_count = int((predictions == 1).sum())
            genuine_count = int((predictions == 0).sum())

            st.subheader("Detection Results")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Transactions", len(predictions))
            col2.metric("Fraudulent Transactions", fraud_count)
            col3.metric("Genuine Transactions", genuine_count)

            st.dataframe(results)

            st.subheader("Download Results")

            csv = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Prediction Results",
                data=csv,
                file_name="fraud_detection_results.csv",
                mime="text/csv"
            )

            st.success("Fraud detection completed!")

else:
    st.info("Please upload a transaction CSV file to begin.")

