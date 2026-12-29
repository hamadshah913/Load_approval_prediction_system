import joblib
import pandas as pd
import streamlit as st

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Loan Approval Prediction System")
st.write("Educational project, not a real lending decision.")

income = st.number_input("Income", min_value=1, value=90000)
credit_score = st.number_input("Credit Score (300-850)", min_value=300,
                               max_value=850, value=600)
loan_amount = st.number_input("Loan Amount", min_value=1, value=25000)
years = st.number_input("Years Employed", min_value=0, max_value=60, value=10)

if st.button("Predict"):
    applicant = pd.DataFrame(
        [[income, credit_score, loan_amount, years]],
        columns=["income", "credit_score", "loan_amount", "years_employed"])
    prob = model.predict_proba(scaler.transform(applicant))[0, 1]

    st.metric("Approval Probability", f"{prob * 100:.2f}%")
    if prob >= 0.5:
        st.success("APPROVED")
    else:
        st.error("REJECTED")
