from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="Spam Detector API", version="0.1.0")

class MailIn(BaseModel):
    text: str

# Load at startup
model = joblib.load("model.pkl")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(mail: MailIn):
    proba = None
    if hasattr(model, "predict_proba"):
        proba_spam = float(model.predict_proba([mail.text])[0][list(model.classes_).index("spam")])
        proba = proba_spam
    label = model.predict([mail.text])[0]
    return {"label": label, "proba_spam": proba}
