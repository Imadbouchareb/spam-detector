import streamlit as st
import joblib
import json
import os

st.set_page_config(page_title="Spam Detector (LogReg)", layout="centered")

st.title("📧 Spam Detector — Logistic Regression")
st.caption("UI minimaliste éco-conçue : pas d'images superflues, composants natifs, calculs strictement nécessaires.")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

@st.cache_data
def load_metrics():
    if os.path.exists("metrics.json"):
        with open("metrics.json") as f:
            return json.load(f)
    return None

model = load_model()
metrics = load_metrics()

st.header("Analyser un email")
text = st.text_area("Collez le texte de l'email :", height=160)
if st.button("Prédire"):
    if text.strip():
        pred = model.predict([text])[0]
        proba = None
        if hasattr(model, "predict_proba"):
            proba_spam = float(model.predict_proba([text])[0][list(model.classes_).index("spam")])
            proba = proba_spam
        st.success(f"Prédiction : **{pred}**" + (f" (proba spam: {proba:.2%})" if proba is not None else ""))
    else:
        st.warning("Veuillez saisir un texte.")

st.header("Performances (dernier entraînement)")
if metrics:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    c2.metric("Precision (spam)", f"{metrics['precision_spam']:.2%}")
    c3.metric("Recall (spam)", f"{metrics['recall_spam']:.2%}")
    c4.metric("F1 (spam)", f"{metrics['f1_spam']:.2%}")

    st.subheader("Graphiques")
    for img in ["reports/confusion.png", "reports/roc.png", "reports/pr.png"]:
        if os.path.exists(img):
            st.image(img, use_column_width=True)
else:
    st.info("Aucun métrique trouvé. Lancez `make train`.")
