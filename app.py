import streamlit as st
import joblib
import pandas as pd

st.title("Titanic Survival Prediction")
st.write("Predict whether a passenger would survive.")

model = joblib.load("model.joblib")

pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["Male", "Female"])
age = st.number_input("Age", 1, 100, 25)
fare = st.number_input("Fare", 0.0, 600.0, 30.0)

if st.button("Predict"):
    sex_value = 0 if sex == "Male" else 1

    data = pd.DataFrame(
        [[pclass, sex_value, age, fare]],
        columns=["pclass", "sex", "age", "fare"]
    )

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.success("Prediction: Survived")
    else:
        st.error("Prediction: Did not survive")
