import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import time

st.set_page_config(page_title="AI Salary Predictor", page_icon="💼", layout="wide")

# ---------- Title ----------
st.title("💼 AI Job Salary Predictor")
st.write("Predict expected salary based on experience using Machine Learning.")

# ---------- Dataset ----------
data = {
    "experience":[1,2,3,4,5,6,7,8,9,10],
    "salary":[30000,35000,42000,48000,55000,63000,72000,80000,90000,100000]
}

df = pd.DataFrame(data)

X = df[["experience"]]
y = df["salary"]

model = LinearRegression()
model.fit(X,y)

# ---------- Layout ----------
col1, col2 = st.columns(2)

with col1:

    st.subheader("📊 Enter Details")

    experience = st.slider("Years of Experience",0,20,2)

    job_role = st.text_input("Job Role")

    education = st.text_input("Education")

    predict = st.button("🚀 Predict Salary")

with col2:

    st.subheader("📈 Salary Trend")

    fig, ax = plt.subplots()

    ax.scatter(df["experience"], df["salary"])
    ax.plot(df["experience"], model.predict(X))

    ax.set_xlabel("Experience")
    ax.set_ylabel("Salary")

    st.pyplot(fig)

# ---------- Prediction ----------
if predict:

    with st.spinner("Analyzing salary prediction..."):
        time.sleep(2)

    prediction = model.predict([[experience]])
    salary = int(prediction[0])

    st.success("Prediction Complete!")

    c1,c2,c3 = st.columns(3)

    c1.metric("Experience", f"{experience} Years")
    c2.metric("Role", job_role)
    c3.metric("Predicted Salary", f"${salary}")

    st.progress(min(salary/100000,1.0))

    st.info("💡 Tip: Higher experience usually leads to better salary growth.")

    st.balloons()

# ---------- Dataset ----------
st.markdown("---")
st.subheader("📂 Dataset Preview")
st.dataframe(df, use_container_width=True)