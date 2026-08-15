# app.py

import streamlit as st
import pandas as pd
import joblib


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)


# --------------------------------------------------
# Load Model
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("churn_model.pkl")


model = load_model()


# --------------------------------------------------
# App Title
# --------------------------------------------------

st.title("📊 Customer Churn Prediction")

st.write(
    "Enter the customer's information below to predict "
    "whether the customer is likely to churn."
)

st.divider()


# --------------------------------------------------
# Customer Information
# --------------------------------------------------

st.subheader("👤 Customer Information")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        ["No", "Yes"]
    )

    partner = st.selectbox(
        "Partner",
        ["No", "Yes"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["No", "Yes"]
    )

with col2:
    tenure = st.number_input(
        "Tenure (months)",
        min_value=0,
        max_value=100,
        value=12
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0,
        step=1.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=800.0,
        step=10.0
    )


# --------------------------------------------------
# Services
# --------------------------------------------------

st.subheader("📱 Services")

col1, col2 = st.columns(2)

with col1:
    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

with col2:
    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )


# --------------------------------------------------
# Contract & Payment
# --------------------------------------------------

st.subheader("💳 Contract & Payment")

col1, col2 = st.columns(2)

with col1:
    contract = st.selectbox(
        "Contract",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

with col2:
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )


# --------------------------------------------------
# Create Input Data
# --------------------------------------------------

input_data = pd.DataFrame({
    "gender": [gender],
    "SeniorCitizen": [
        1 if senior_citizen == "Yes" else 0
    ],
    "Partner": [partner],
    "Dependents": [dependents],
    "tenure": [tenure],
    "PhoneService": [phone_service],
    "MultipleLines": [multiple_lines],
    "InternetService": [internet_service],
    "OnlineSecurity": [online_security],
    "OnlineBackup": [online_backup],
    "DeviceProtection": [device_protection],
    "TechSupport": [tech_support],
    "StreamingTV": [streaming_tv],
    "StreamingMovies": [streaming_movies],
    "Contract": [contract],
    "PaperlessBilling": [paperless_billing],
    "PaymentMethod": [payment_method],
    "MonthlyCharges": [monthly_charges],
    "TotalCharges": [total_charges]
})


# --------------------------------------------------
# Prediction
# --------------------------------------------------

st.divider()

if st.button(
    "🔮 Predict Customer Churn",
    use_container_width=True
):

    try:

        prediction = model.predict(input_data)

        # Prediction result
        result = prediction[0]

        if result == 1 or str(result).lower() in ["yes", "churn", "true"]:

            st.error(
                "⚠️ Customer is likely to CHURN."
            )

            st.warning(
                "Business Recommendation: "
                "Consider offering a retention discount, "
                "personalized plan, or customer support."
            )

        else:

            st.success(
                "✅ Customer is likely to STAY."
            )

            st.info(
                "The customer currently shows a lower "
                "risk of churn."
            )

        # Probability if model supports predict_proba
        if hasattr(model, "predict_proba"):

            probability = model.predict_proba(input_data)

            churn_probability = probability[0][1] * 100

            st.metric(
                "Churn Probability",
                f"{churn_probability:.2f}%"
            )

    except Exception as e:

        st.error(
            "Prediction failed. Please check that the "
            "input columns match the columns used during training."
        )

        st.exception(e)


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Customer Churn Prediction | Machine Learning Internship | Week 5"
)