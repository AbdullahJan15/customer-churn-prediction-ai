from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "churn_pipeline.joblib"
SCHEMA_PATH = BASE_DIR / "artifacts" / "feature_schema.json"

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="wide")
st.title("📊 Customer Churn Prediction")
st.caption("An educational machine-learning demonstration using the IBM Telco Customer Churn sample dataset.")

if not MODEL_PATH.is_file() or not SCHEMA_PATH.is_file():
    st.error("The model files are missing. Make sure artifacts/churn_pipeline.joblib and artifacts/feature_schema.json are included in the repository.")
    st.stop()

@st.cache_resource
def load_assets():
    fitted_model = joblib.load(MODEL_PATH)
    feature_schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return fitted_model, feature_schema

try:
    model, schema = load_assets()
except Exception as exc:
    st.error(f"The model could not be loaded: {exc}")
    st.stop()

st.write("Enter a hypothetical customer profile to estimate the model's churn probability.")
threshold = st.sidebar.slider(
    "Classification threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05,
    help="Lower thresholds label more customers as likely to churn; this changes the label, not the probability."
)

values = {}
with st.form("customer_form"):
    left, right = st.columns(2)
    for i, (field, spec) in enumerate(schema.items()):
        target = left if i % 2 == 0 else right
        with target:
            if spec["type"] == "number":
                default = float(spec["default"])
                values[field] = st.number_input(
                    field, value=default, step=1.0 if default.is_integer() else 0.1
                )
            else:
                options = spec.get("options", []) or [str(spec["default"])]
                default = spec.get("default", options[0])
                index = options.index(default) if default in options else 0
                values[field] = st.selectbox(field, options, index=index)
    submitted = st.form_submit_button("Predict churn", type="primary")

if submitted:
    input_df = pd.DataFrame([values], columns=list(schema.keys()))
    try:
        probability = float(model.predict_proba(input_df)[0, 1])
        prediction = probability >= threshold
        st.divider()
        st.subheader("Prediction result")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Estimated churn probability", f"{probability:.1%}")
        with col2:
            st.metric("Model classification", "Likely to churn" if prediction else "Likely to stay")
        st.progress(min(max(probability, 0.0), 1.0))
        st.caption(f"The current classification threshold is {threshold:.0%}. Changing it changes the label, not the estimated probability.")
    except Exception as exc:
        st.error(f"Prediction failed. Please check the entered values. Details: {exc}")

st.info(
    "Educational demonstration only. The sample data represents a fictional telecom company. "
    "Predictions are uncertain and should not be used to make real customer decisions."
)
