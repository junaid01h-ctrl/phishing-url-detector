import joblib
import pandas as pd
import streamlit as st
from features import FEATURE_NAMES, extract_features

st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️")
st.title("🛡️ Phishing URL Detector")
st.caption("Lexical feature engineering + scikit-learn classifier")

bundle = joblib.load("model.pkl")
model = bundle["pipeline"]

url = st.text_input("Paste a URL to inspect", placeholder="https://example.com/login")

if st.button("Analyze URL") and url.strip():
    feats = extract_features(url)
    X_one = pd.DataFrame([feats])[FEATURE_NAMES]
    prob = float(model.predict_proba(X_one)[0, 1])
    pred = int(prob >= 0.5)

    if pred == 1:
        st.error(f"Phishing Risk Detected — Probability: {prob:.1%}")
    else:
        st.success(f"Likely Legitimate — Phishing Probability: {prob:.1%}")

    st.subheader("Extracted URL Signals")
    st.dataframe(pd.DataFrame([feats]).T.rename(columns={0: "Value"}), use_container_width=True)