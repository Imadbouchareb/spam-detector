# Real-Estate AI — Proposition

## Besoins identifiés (exemples)
- **Estimation de prix** en temps réel (transactions + caractéristiques + géolocalisation).
- **Scoring de leads** pour agences (probabilité de conversion).
- **Détection d'anomalies** sur annonces (fraudes, incohérences).
- **Prévision de temps de vente** (time-on-market).
- **Recommandation** de biens similaires.

## Modèle proposé (exemple: Estimation de prix)
- **Features**: surface, pièces, localisation (lat/lon ou encodage quartier), étage, DPE, années, proximité transports, texte d'annonce (embedding TF-IDF ou modèle linguistique).
- **Modèles**: Gradient Boosting (XGBoost/LightGBM) ou CatBoost; baseline: LinearRegression/Ridge.
- **KPIs**: MAE, MAPE, R²; latence inference; couverture géographique.

## Agile & ML Ops
- Board (Trello/Jira/GitHub Projects): Epics -> User stories -> Tasks (screens à fournir).
- CI/CD: tests unitaires + qualité (pytest), build d'image (Docker), déploiement (staging -> prod).
- Versionning: code (Git) + données (DVC) + modèles (MLflow/DVC).
- Pipeline: dvc.yaml (préprocess -> train -> eval -> package -> deploy).

Voir `KPIs.md`, `src/train_realestate.py`, `scaling.md`.
