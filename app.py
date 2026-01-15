import streamlit as st
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

# ---------------------------
# Page config
# ---------------------------
st.set_page_config(
    page_title="Diabetes Prediction App",
    page_icon="🩺",
    layout="wide"
)

# ---------------------------
# Load model safely
# ---------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "random_forest_diabetes.pkl")
model = joblib.load(MODEL_PATH)

# ---------------------------
# Title section
# ---------------------------
st.markdown(
    """
    <h1 style='text-align: center; color: #ff4b4b;'>🩺 Diabetes Prediction System</h1>
    <p style='text-align: center; font-size:18px;'>
    ML-powered web app to predict diabetes risk with confidence
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# ---------------------------
# Layout: Inputs | Output
# ---------------------------
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📋 Patient Information")

    pregnancies = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose Level", 0, 300, 120)
    blood_pressure = st.number_input("Blood Pressure", 0, 200, 70)
    skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)
    insulin = st.number_input("Insulin Level", 0, 900, 80)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    age = st.number_input("Age", 1, 120, 30)

with col2:
    st.subheader("📊 Prediction Result")

    if st.button("🔍 Predict Diabetes", use_container_width=True):
        input_data = np.array([[pregnancies, glucose, blood_pressure,
                                 skin_thickness, insulin, bmi, dpf, age]])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1] * 100

        if prediction == 1:
            st.error("⚠️ High Risk of Diabetes")
        else:
            st.success("✅ Low Risk of Diabetes")

        st.metric(label="Diabetes Probability", value=f"{probability:.2f}%")
        st.progress(int(probability))

        # ---------------------------
        # Graph: Risk visualization
        # ---------------------------
        st.subheader("📈 Risk Visualization")

        fig, ax = plt.subplots()
        ax.bar(["Diabetes Risk"], [probability])
        ax.set_ylim(0, 100)
        ax.set_ylabel("Probability (%)")
        ax.set_title("Predicted Diabetes Risk")
        st.pyplot(fig)

# ---------------------------
# Footer
# ---------------------------
st.divider()
st.markdown(
    """
    <div style='text-align:center; color:gray;'>
    Built with ❤️ using Random Forest + GridSearchCV + Streamlit<br>
    End-to-End Machine Learning Project
    </div>
    """,
    unsafe_allow_html=True
)
