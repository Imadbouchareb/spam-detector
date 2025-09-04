import pandas as pd
import joblib
from sklearn.metrics import accuracy_score

def test_model_accuracy():
    df = pd.read_csv("data/emails.csv")
    X, y = df["text"].astype(str), df["label"].astype(str)
    model = joblib.load("model.pkl")
    preds = model.predict(X)
    score = accuracy_score(y, preds)
    assert score >= 0.8, f"Accuracy trop faible : {score:.3f}"
