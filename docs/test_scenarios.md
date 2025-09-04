# Scénarios de test

## Scénario de test **vertical** (E2E: donnée -> modèle -> API -> UI)
1. **Donnée** : Ajouter `data/emails.csv` (nouvelle version) avec 10 spams et 10 non-spams.
2. **Pipeline** : Lancer `dvc repro` (ou `make train`) -> `model.pkl`, `metrics.json`, `reports/*.png` sont régénérés.
3. **API** : Lancer `make api` puis requête POST `/predict` avec un texte contenant des mots typiques de spam -> réponse `label=spam` avec proba élevée.
4. **UI** : Lancer `make app`, coller le même texte -> vérifier cohérence entre UI et API.
5. **Qualité** : Vérifier `pytest` passe, accuracy ≥ 80%.
6. **Traçabilité** : Commit + Push -> GitHub Actions exécute les tests.

## Scénario de test **horizontal** (robustesse sur cas variés au même niveau)
- Cas 1 : Email vide -> API retourne 422 (validation Pydantic) / UI affiche un avertissement.
- Cas 2 : Email très long (copy-paste newsletter) -> modèle renvoie un résultat en < 1s.
- Cas 3 : Email légitime avec mots "trigger" (ex: "prize" dans un contexte business) -> précision raisonnable (faible faux-positif).
- Cas 4 : Email en français, en anglais, avec emojis -> pas d'erreur, prédiction retournée.
- Cas 5 : 100 requêtes API en rafale -> latence et mémoire sous contrôle (profilage manuel).

