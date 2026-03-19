import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("mchat_model.pkl")

st.set_page_config(page_title="Autism Screening System")

st.title("Autism Screening System (M-CHAT)")
st.write("Please answer all questions:")

st.warning("This tool is for screening purposes only. Consult a medical professional for diagnosis.")

questions = [
"Does your child enjoy being swung?",
"Does your child take interest in other children?",
"Does your child like climbing?",
"Does your child enjoy playing peek-a-boo?",
"Does your child pretend play?",
"Does your child point to ask for something?",
"Does your child point to indicate interest?",
"Does your child play properly with toys?",
"Does your child bring objects to show you?",
"Does your child make eye contact?",
"Does your child seem oversensitive to noise?",
"Does your child smile in response?",
"Does your child imitate you?",
"Does your child respond to name?",
"Does your child follow pointing?",
"Does your child walk?",
"Does your child look where you are looking?",
"Does your child make unusual finger movements?",
"Does your child try to attract attention?",
"Have you wondered if your child is deaf?",
"Does your child understand what people say?",
"Does your child stare at nothing?",
"Does your child check your reaction?"
]

answers = []

for i, q in enumerate(questions):
    ans = st.radio(q, ["Yes", "No"], key=i)
    answers.append(1 if ans == "Yes" else 0)

if st.button("Submit"):

    input_data = np.array(answers).reshape(1, -1)

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"High Autism Risk ⚠ (Confidence: {probability:.2f})")
    else:
        st.success(f"Low Autism Risk ✅ (Confidence: {probability:.2f})")