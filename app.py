

import streamlit as st
import numpy as np
import joblib
import os

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #f5f7ff, #eef2ff);
    }

    .main-title {
        text-align: center;
        color: #312e81;
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .sub-title {
        text-align: center;
        color: #64748b;
        font-size: 17px;
        margin-bottom: 30px;
    }

    .section-title {
        color: #3730a3;
        font-size: 23px;
        font-weight: 700;
        margin-bottom: 15px;
    }

    .result-card {
        background: white;
        padding: 25px;
        border-radius: 15px;
        border-left: 6px solid #6366f1;
        box-shadow: 0 4px 15px rgba(0,0,0,0.06);
        margin-top: 15px;
    }

    .result-text {
        color: #312e81;
        font-size: 28px;
        font-weight: 800;
    }

    div.stButton > button {
        background: linear-gradient(90deg, #4f46e5, #7c3aed);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 12px 25px;
        font-size: 17px;
        font-weight: 700;
        width: 100%;
    }

    div.stButton > button:hover {
        background: linear-gradient(90deg, #3730a3, #6d28d9);
        color: white;
    }

    [data-testid="stMetric"] {
        background: white;
        padding: 15px;
        border-radius: 12px;
        box-shadow: 0 3px 12px rgba(0,0,0,0.05);
    }

    [data-testid="stSidebar"] {
        background-color: #e0e7ff;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD TRAINED MODEL ----------------

MODEL_PATH = "gaussian_nb_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Keep gaussian_nb_model.pkl in the project folder.")
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"Unable to load the model: {e}")
    st.stop()


# ---------------- CLASS LABELS ----------------

class_names = {
    0: "Iris-setosa",
    1: "Iris-versicolor",
    2: "Iris-virginica"
}

flower_images = {
    "Iris-setosa": "🌼",
    "Iris-versicolor": "🌺",
    "Iris-virginica": "🌸"
}


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">🌸 Iris Flower Classification</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Machine Learning Prediction Application using Gaussian Naive Bayes'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.title("🌿 About Project")

    st.write(
        "This application predicts the species of an Iris flower "
        "based on its physical measurements."
    )

    st.subheader("Machine Learning Model")
    st.info("Gaussian Naive Bayes")

    st.subheader("Input Features")
    st.write("1. Sepal Length")
    st.write("2. Sepal Width")
    st.write("3. Petal Length")
    st.write("4. Petal Width")

    st.subheader("Target Classes")
    st.write("🌼 Iris-setosa")
    st.write("🌺 Iris-versicolor")
    st.write("🌸 Iris-virginica")

    st.divider()
    st.caption("Built with Python, Scikit-learn and Streamlit")


# ---------------- INPUT FEATURES ----------------

st.markdown(
    '<div class="section-title">📏 Enter Flower Measurements</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.slider(
        "Sepal Length (cm)",
        min_value=4.3,
        max_value=7.9,
        value=5.1,
        step=0.1
    )

    sepal_width = st.slider(
        "Sepal Width (cm)",
        min_value=2.0,
        max_value=4.4,
        value=3.5,
        step=0.1
    )

with col2:
    petal_length = st.slider(
        "Petal Length (cm)",
        min_value=1.0,
        max_value=6.9,
        value=1.4,
        step=0.1
    )

    petal_width = st.slider(
        "Petal Width (cm)",
        min_value=0.1,
        max_value=2.5,
        value=0.2,
        step=0.1
    )


# ---------------- INPUT SUMMARY ----------------

st.divider()

st.markdown(
    '<div class="section-title">📊 Input Summary</div>',
    unsafe_allow_html=True
)

m1, m2, m3, m4 = st.columns(4)

m1.metric("Sepal Length", f"{sepal_length} cm")
m2.metric("Sepal Width", f"{sepal_width} cm")
m3.metric("Petal Length", f"{petal_length} cm")
m4.metric("Petal Width", f"{petal_width} cm")


# ---------------- PREDICTION ----------------

st.divider()

if st.button("🔍 Predict Flower Species"):

    # Maintain the exact feature order used during model training
    input_data = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    predicted_species = class_names[int(prediction)]

    # Prediction result
    st.markdown(
        '<div class="section-title">🎯 Prediction Result</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="result-card">
            <div style="font-size:18px; color:#64748b;">
                Predicted Flower Species
            </div>
            <div class="result-text">
                {flower_images[predicted_species]} {predicted_species}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Probability results
    st.markdown("### 📈 Prediction Probabilities")

    for class_id, probability in zip(model.classes_, probabilities):
        flower_name = class_names[int(class_id)]

        st.write(
            f"**{flower_name}** : {probability:.2%}"
        )

        st.progress(float(probability))

    st.success("Prediction completed successfully!")

    st.caption(
        "Probabilities represent the model's estimated class probabilities, "
        "not guaranteed real-world confidence."
    )


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748b; padding:15px;">
        Iris Flower Classification | Gaussian Naive Bayes |
        Built using Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
