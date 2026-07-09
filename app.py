import streamlit as st
import pandas as pd
import joblib
from src.preprocess import preprocess_input

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("models/churn_model.pkl")
scaler = joblib.load("models/scaler.pkl")
features = joblib.load("models/features.pkl")

# -----------------------------
# Title
# -----------------------------
st.title("📊 Customer Churn Prediction Dashboard")

st.write(
    "Predict whether a customer is likely to leave the company."
)

st.markdown("---")

# -----------------------------
# Sidebar
# -----------------------------
# st.sidebar.header("Customer Information")
# gender = st.sidebar.selectbox(
#     "Gender",
#     ["Female", "Male"]
# )

# senior = st.sidebar.selectbox(
#     "Senior Citizen",
#     ["No", "Yes"]
# )

# partner = st.sidebar.selectbox(
#     "Partner",
#     ["No", "Yes"]
# )

# dependents = st.sidebar.selectbox(
#     "Dependents",
#     ["No", "Yes"]
# )

# phone = st.sidebar.selectbox(
#     "Phone Service",
#     ["No", "Yes"]
# )

# internet = st.sidebar.selectbox(
#     "Internet Service",
#     ["DSL", "Fiber optic", "No"]
# )

# contract = st.sidebar.selectbox(
#     "Contract",
#     ["Month-to-month", "One year", "Two year"]
# )

# tenure = st.sidebar.slider(
#     "Tenure (Months)",
#     0,
#     72,
#     12
# )

# monthly = st.sidebar.number_input(
#     "Monthly Charges",
#     min_value=18.25,
#     max_value=120.0,
#     value=70.0
# )

# payment = st.sidebar.selectbox(
#     "Payment Method",
#     [
#         "Electronic check",
#         "Mailed check",
#         "Bank transfer (automatic)",
#         "Credit card (automatic)"
#     ]
# )

# predict = st.sidebar.button("Predict")

## form 2 
st.subheader("Customer Information")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])

    senior = st.selectbox(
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

    phone = st.selectbox(
        "Phone Service",
        ["No", "Yes"]
    )

with col2:

    tenure = st.slider(
        "Tenure",
        0,
        72,
        12
    )

    monthly = st.number_input(
        "Monthly Charges",
        18.25,
        120.00,
        70.00
    )

    internet = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    contract = st.selectbox(
        "Contract",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )
    
# button 
predict = st.button(
    "Predict Customer Churn",
    use_container_width=True
)

if predict:

    input_data = {

        "SeniorCitizen": 1 if senior == "Yes" else 0,

        "tenure": tenure,

        "MonthlyCharges": monthly,

        "TotalCharges": tenure * monthly,

        "gender": gender,

        "Partner": partner,

        "Dependents": dependents,

        "PhoneService": phone,

        "InternetService": internet,

        "Contract": contract,

        "PaymentMethod": payment

    }

    input_df = preprocess_input(input_data, features)

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]

    probability = model.predict_proba(input_scaled)[0][1]
    
    st.markdown("---")

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error("🔴 High Risk Customer")

    else:

        st.success("🟢 Low Risk Customer")

    st.metric(
        "Churn Probability",
        f"{probability*100:.2f}%"
    )
    
    st.subheader("Recommendation")

    if probability > 0.7:

        st.warning("""
        • Offer Annual Contract

        • Provide Discount

        • Premium Customer Support
        """)

    elif probability > 0.4:

        st.info("""
        • Contact Customer

        • Offer Better Plan
        """)

    else:

        st.success("""
        Customer is likely to stay.
        """)
        
# -----------------------------
# Sidebar Branding
# -----------------------------

st.sidebar.markdown("---")

st.sidebar.markdown("## 👨‍💻 Developer")

st.sidebar.write("**Aditya Kumar**")

st.sidebar.write("🎓 B.Tech AIML")

st.sidebar.write("📊 Machine Learning Project")

st.sidebar.write("🧠 Customer Churn Prediction")

st.sidebar.markdown("---")

st.sidebar.info(
    """
**Model Used**

🌲 Random Forest

Accuracy: **79.31%**

ROC-AUC: **0.70**
"""
)
