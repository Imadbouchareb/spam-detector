# spam-detector

Pipeline minimaliste de détection de spam (régression logistique) avec **scikit-learn**, **DVC**, **pytest**, **CI GitHub Actions**, **Streamlit** (UI éco-conçue) et **FastAPI** (API).

## Pré-requis
- Python 3.9+
- Git
- (Optionnel) DVC (`pip install dvc`), un remote (S3, GDrive, etc.) si vous voulez externaliser les datasets

## Installation rapide
```bash
git clone <votre_repo> spam-detector
cd spam-detector
python -m venv .venv && source .venv/bin/activate  # ou .venv\Scripts\activate sous Windows
pip install -r requirements.txt
```

## Données
Un petit dataset jouet est fourni dans `data/emails.csv` (colonnes: `text`, `label` avec valeurs `spam` ou `non-spam`).

### Versionner les données avec DVC (recommandé)
```bash
dvc init
dvc add data/emails.csv
git add data/.gitignore data/emails.csv.dvc .dvc .dvcignore
git commit -m "Ajout du dataset versionné avec DVC"
# (Optionnel) dvc remote add -d origin s3://...  # ou gdrive://..., etc.
# (Optionnel) dvc push
```

> Astuce: le pipeline DVC inclus (`dvc.yaml`) relancera l'entraînement automatiquement si `data/emails.csv` change :
```bash
dvc repro
```

## Entraînement
```bash
make train   # -> crée model.pkl et reports/*.png + metrics.json
```

## Tests
```bash
pytest -q
```

## Lancer l'API
```bash
make api     # FastAPI sur http://127.0.0.1:8000/docs
```

## Lancer l'app Streamlit (UI éco-conçue)
```bash
make app     # Streamlit sur http://localhost:8501
```

## CI
Un workflow GitHub Actions (`.github/workflows/ci.yml`) exécute les tests à chaque commit / PR.

## Notebook
Dans `notebooks/analysis.ipynb` et `notebooks/analysis.py` (format jupytext), plusieurs graphiques : matrice de confusion, ROC, PR, et top coefficients.

## Structure
```
spam-detector/
├── api/main.py
├── app/streamlit_app.py
├── data/emails.csv
├── Makefile
├── notebooks/analysis.ipynb
├── notebooks/analysis.py
├── reports/ (images générées)
├── tests/ (pytest)
├── train.py
├── requirements.txt
├── dvc.yaml
└── .github/workflows/ci.yml
```

---

## Partie 2 (Immobilier) – dossier `real-estate-ai/`
- Besoins identifiés, KPIs, et modèle proposé (README).
- Exemple d'approche Agile/ML Ops (board -> user stories -> pipeline).
- Exemples de tests & montée en charge (ajout de données + réentraînement auto).
