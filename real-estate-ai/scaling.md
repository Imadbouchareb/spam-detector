# Scaling & Réentraînement

## Ajouter des données
1. Ajouter `data/real_estate.csv` (nouvelles transactions).
2. `dvc add data/real_estate.csv && git commit -m "maj data"`
3. `dvc repro` -> réentraîne le modèle et regénère les graphes.

## Les performances s'améliorent-elles ?
- **Souvent oui** si nouvelles données couvrent de nouvelles zones/segments -> meilleure généralisation.
- **Pas toujours** si bruit, dérive de concept, features peu informatives -> régularisation, nettoyage, features.
- Surveillez MAE/MAPE par segment pour détecter les régressions locales.

## Améliorations techniques
- **Hyperparamètres**: recherche bayésienne + **validation croisée** spatio-temporelle.
- **Changer de modèle**: CatBoost/LightGBM, modèles géospatiaux (GAM), réseaux (tabular transformers).
- **Optimiseurs**: pour modèles NN, AdamW avec **weight decay**.
- **Nettoyage**: outliers, adresses impossibles, DPE manquants.
- **Équilibrage**: si classification (ex: lead scoring) — class weights / SMOTE avec prudence.
- **Feature engineering**: densité d'annonces par zone, temps vers RER/métro, encodage cible régularisé.
- **Réduction de dimensions**: PCA/UMAP sur embeddings texte d'annonce.
- **Plus de données**: DVF, open data transports, écoles.
- **Adaptation des poids / fine-tuning**: si modèle texte pré-entraîné.
- **Régularisation**: dropout/batch norm pour NN; L1/L2 pour linéaires.
- **KPI**: ajouter MAE par décile de prix, calibration.
- **Supervision**: alertes drift, seuils d'alerte.
- **Drift regulation**: déclencher réentraînement si PSI > 0.2.
- **Transfer learning**: embeddings BERT immobiliers, pretrain FR.
