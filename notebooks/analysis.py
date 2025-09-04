# %% [markdown]
# # Analyse du modèle — Logistic Regression (Spam Detector)
# 
# Graphiques proposés :
# - Matrice de confusion
# - Courbe ROC
# - Courbe Precision/Recall
# - Top coefficients (mots indicateurs de spam/ham)
# 
# Lancez d'abord `make train` pour générer `model.pkl` et `reports/*.png`.

# %%
import joblib, json, os, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve

df = pd.read_csv("../data/emails.csv")
model = joblib.load("../model.pkl")
X, y = df["text"].astype(str), df["label"].astype(str)

# %% [markdown]
# ## Matrice de confusion (sur l'ensemble complet)
# *(Pour un vrai rapport, utilisez un set de test tenu à part ou une CV)*

# %%
pred = model.predict(X)
cm = confusion_matrix(y, pred, labels=["non-spam","spam"])
fig, ax = plt.subplots()
im = ax.imshow(cm)
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["non-spam","spam"]); ax.set_yticklabels(["non-spam","spam"])
ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
for (i,j), v in np.ndenumerate(cm):
    ax.text(j, i, int(v), ha="center", va="center")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## ROC & PR

# %%
proba = model.predict_proba(X)[:, list(model.classes_).index("spam")]
y_bin = (y=="spam").astype(int)
fpr, tpr, _ = roc_curve(y_bin, proba); roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}"); plt.plot([0,1],[0,1],"--")
plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(); plt.tight_layout(); plt.show()

prec, rec, _ = precision_recall_curve(y_bin, proba)
plt.figure()
plt.plot(rec, prec); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## Top coefficients

# %%
# Extraire le vocabulaire et les coefficients
vec = model.named_steps["tfidf"]
clf = model.named_steps["clf"]
feature_names = np.array(vec.get_feature_names_out())
coefs = clf.coef_[0]

top_spam_idx = np.argsort(coefs)[-15:][::-1]
top_ham_idx  = np.argsort(coefs)[:15]

plt.figure(figsize=(8,4))
plt.barh(feature_names[top_spam_idx][::-1], coefs[top_spam_idx][::-1])
plt.title("Top tokens -> SPAM"); plt.tight_layout(); plt.show()

plt.figure(figsize=(8,4))
plt.barh(feature_names[top_ham_idx], coefs[top_ham_idx])
plt.title("Top tokens -> NON-SPAM"); plt.tight_layout(); plt.show()
