import os
import joblib
import pandas as pd
import streamlit as st


# --------------------------------
# Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)


# --------------------------------
# Paths
# --------------------------------

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "churn_model.pkl"
)


# --------------------------------
# Load Model
# --------------------------------

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        return None

    return joblib.load(MODEL_PATH)


model = load_model()


# --------------------------------
# Header
# --------------------------------

st.title("📊 Customer Churn Prediction System")

st.write(
    """
    This machine learning application predicts whether
    a customer is likely to leave the company.
    """
)

st.divider()


# --------------------------------
# Sidebar
# --------------------------------

st.sidebar.header("About")

st.sidebar.info(
    """
    This project uses machine learning classification
    algorithms to predict customer churn.

    Models compared:
    - Logistic Regression
    - Decision Tree
    - Random Forest
    """
)


# --------------------------------
# Input Form
# --------------------------------

st.subheader("Enter Customer Information")

col1, col2, col3 = st.columns(3)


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
        "Has Partner?",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Has Dependents?",
        ["Yes", "No"]
    )

    tenure = st.slider(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12
    )


with col2:

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        [
            "No",
            "Yes",
            "No phone service"
        ]
    )

    internet_service = st.selectbox(
        "Internet Service",
        [
            "DSL",
            "Fiber optic",
            "No"
        ]
    )

    online_security = st.selectbox(
        "Online Security",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )

    online_backup = st.selectbox(
        "Online Backup",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )

    device_protection = st.selectbox(
        "Device Protection",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )


with col3:

    tech_support = st.selectbox(
        "Tech Support",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )

    contract = st.selectbox(
        "Contract Type",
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

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )


# --------------------------------
# Charges
# --------------------------------

st.subheader("Billing Information")

billing_col1, billing_col2 = st.columns(2)

with billing_col1:

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=200.0,
        value=70.0,
        step=1.0
    )


with billing_col2:

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        max_value=10000.0,
        value=1000.0,
        step=10.0
    )


# --------------------------------
# Prediction
# --------------------------------

st.divider()

if st.button(
    "🔍 Predict Churn Risk",
    use_container_width=True
):

    if model is None:

        st.error(
            """
            Model not found.

            Please run:

            python src/train_model.py
            """
        )

    else:

        senior_value = (
            1 if senior_citizen == "Yes"
            else 0
        )

        customer_data = pd.DataFrame({
            "gender": [gender],
            "SeniorCitizen": [senior_value],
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

        prediction = model.predict(
            customer_data
        )[0]

        probability = model.predict_proba(
            customer_data
        )[0][1]

        st.subheader("Prediction Result")

        metric_col1, metric_col2 = st.columns(2)

        with metric_col1:

            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

        with metric_col2:

            risk_level = (
                "High"
                if probability >= 0.5
                else "Low"
            )

            st.metric(
                "Risk Level",
                risk_level
            )

        if prediction == 1:

            st.error(
                "⚠️ High Risk: Customer is likely to churn."
            )

            st.warning(
                """
                Recommended Actions:

                - Offer a personalized retention discount
                - Contact the customer proactively
                - Provide long-term contract incentives
                - Improve technical support experience
                """
            )

        else:

            st.success(
                "✅ Low Risk: Customer is likely to stay."
            )

            st.info(
                """
                Recommended Actions:

                - Maintain current service quality
                - Offer loyalty rewards
                - Continue personalized engagement
                """
            )


# --------------------------------
# Footer
# --------------------------------

st.divider()

st.caption(
    "Machine Learning Project | Customer Churn Prediction"
)