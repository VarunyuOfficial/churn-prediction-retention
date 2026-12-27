from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="Churn Risk Dashboard", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(BASE / "models" / "churn_model.joblib")


@st.cache_data
def load_scores():
    return pd.read_csv(BASE / "models" / "customer_risk_scores.csv")

model = load_model()
scores = load_scores()
cut_medium, cut_high, cut_critical = scores["risk_score"].quantile([0.5, 0.8, 0.95])


def tier_of(score):
    if score >= cut_critical:
        return "Critical"
    if score >= cut_high:
        return "High"
    if score >= cut_medium:
        return "Medium"
    return "Low"


def recommend(c):
    tips = []
    if c["Contract"] == "Month-to-month":
        tips.append("Offer a discount to move to a 1-year or 2-year contract.")
    if c["InternetService"] == "Fiber optic" and (c["TechSupport"] == "No" or c["OnlineSecurity"] == "No"):
        tips.append("Offer a free 3-month trial of Tech Support / Online Security.")
    if c["PaymentMethod"] == "Electronic check":
        tips.append("Give a small credit for switching to automatic payment.")
    if c["tenure"] <= 12:
        tips.append("Add an onboarding call during the first year.")
    return tips or ["No specific rule triggered - keep monitoring."]


st.title("Customer Churn Prediction & Retention Intelligence")
tab1, tab2 = st.tabs(["Predict one customer", "Risk dashboard"])

# ---------------- Tab 1: predict one customer ----------------
with tab1:
    st.write("Fill in the customer profile, then read the risk result below.")
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 6)
        monthly = st.number_input("Monthly charges", 15.0, 130.0, 70.0, step=0.5)
    with c2:
        phone = st.selectbox("Phone service", ["Yes", "No"])
        lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
        protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
    with c3:
        support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
        )

    customer = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": lines,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": tenure * monthly # approximation: months x monthly charge
    }
    score = float(model.predict_proba(pd.DataFrame([customer]))[0, 1])
    tier = tier_of(score)

    st.subheader(f"Risk tier: {tier}")
    st.metric("Risk score (0-1, higher = riskier)", f"{score:.2f}")
    st.caption("The score is for ranking customers. Tiers come from how this customer compares with all customers.")
    st.write("**Suggested retention actions:**")
    for tip in recommend(customer):
        st.write(f"- {tip}")

# ---------------- Tab 2: dashboard ----------------
with tab2:
    st.write("Customers ranked by risk score (scores come from cross-validation, so they are not 'seen' by the model).")
    tier_counts = scores["risk_tier"].value_counts().reindex(["Critical", "High", "Medium", "Low"])
    cols = st.columns(4)
    for col, tier_name in zip(cols, tier_counts.index):
        col.metric(tier_name, int(tier_counts[tier_name]))

    st.subheader("Actual churn rate by tier")
    rate = scores.groupby("risk_tier")["Churn"].mean().reindex(["Low", "Medium", "High", "Critical"])
    st.bar_chart(rate)

    st.subheader("Top at-risk customers")
    contract_filter = st.selectbox("Filter by contract", ["All"] + sorted(scores["Contract"].unique()))
    view = scores if contract_filter == "All" else scores[scores["Contract"] == contract_filter]
    st.dataframe(
        view.sort_values("risk_score", ascending=False).head(500).round(3),
        width="stretch"
    )