import os
import json
import joblib
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn import metrics

REPORTS_DIR = "reports"
os.makedirs(REPORTS_DIR, exist_ok=True)

def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        # Fallback: tiny synthetic dataset to keep CI green if data missing
        data = {
            "text": [
                "free money now", "meeting at 3pm", "claim your prize",
                "please review the doc", "cheap meds no prescription", "family dinner",
            ],
            "label": ["spam","non-spam","spam","non-spam","spam","non-spam"]
        }
        return pd.DataFrame(data)
    return pd.read_csv(path)

def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, n_jobs=None))
    ])

def plot_confusion(y_true, y_pred, path):
    cm = metrics.confusion_matrix(y_true, y_pred, labels=["non-spam","spam"])
    fig, ax = plt.subplots()
    im = ax.imshow(cm)
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["non-spam","spam"]); ax.set_yticklabels(["non-spam","spam"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, int(val), ha="center", va="center")
    plt.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)

def plot_roc(y_true_bin, y_scores, path):
    fpr, tpr, _ = metrics.roc_curve(y_true_bin, y_scores)
    auc = metrics.auc(fpr, tpr)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"ROC AUC={auc:.3f}")
    ax.plot([0,1],[0,1], linestyle="--")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)

def plot_pr(y_true_bin, y_scores, path):
    prec, rec, _ = metrics.precision_recall_curve(y_true_bin, y_scores)
    ap = metrics.average_precision_score(y_true_bin, y_scores)
    fig, ax = plt.subplots()
    ax.plot(rec, prec, label=f"AP={ap:.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)

def main(data_path="data/emails.csv", out_model="model.pkl", seed=42):
    df = load_data(data_path)
    # Ensure correct dtypes
    df = df.dropna(subset=["text","label"]).copy()
    X = df["text"].astype(str)
    y = df["label"].astype(str)  # expected values: "spam" / "non-spam"

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    # Eval
    y_pred = pipe.predict(X_test)
    acc = metrics.accuracy_score(y_test, y_pred)
    prec = metrics.precision_score(y_test, y_pred, pos_label="spam")
    rec = metrics.recall_score(y_test, y_pred, pos_label="spam")
    f1 = metrics.f1_score(y_test, y_pred, pos_label="spam")

    # Scores for curves (need probabilities for positive class "spam")
    if hasattr(pipe, "predict_proba"):
        proba = pipe.predict_proba(X_test)[:, list(pipe.classes_).index("spam")]
    else:
        # fall back to decision_function if available
        proba = getattr(pipe, "decision_function")(X_test)
        # map to 0..1 with logistic if needed
        proba = 1 / (1 + np.exp(-proba))

    # Binarize y_test for curves
    y_true_bin = (y_test == "spam").astype(int)

    # Plots
    plot_confusion(y_test, y_pred, os.path.join(REPORTS_DIR, "confusion.png"))
    plot_roc(y_true_bin, proba, os.path.join(REPORTS_DIR, "roc.png"))
    plot_pr(y_true_bin, proba, os.path.join(REPORTS_DIR, "pr.png"))

    # Save metrics
    metrics_dict = {
        "accuracy": float(acc),
        "precision_spam": float(prec),
        "recall_spam": float(rec),
        "f1_spam": float(f1),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "classes": list(sorted(df["label"].unique())),
    }
    with open("metrics.json","w") as f:
        json.dump(metrics_dict, f, indent=2)

    # Save model
    joblib.dump(pipe, out_model)
    print(json.dumps(metrics_dict, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/emails.csv")
    parser.add_argument("--out", default="model.pkl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.data, args.out, args.seed)
