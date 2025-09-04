# Remontée de bug (exemple)

**Titre**: Faux-positifs sur emails contenant le mot *prize* en contexte légitime

**Environnement**: model v0.1.0 (commit abc123), dataset v3 (DVC), API 0.1.0

**Étapes pour reproduire**:
1. Lancer `make api`
2. POST `/predict` avec texte: "Prize list for Q3 awards attached. Please review."
3. Résultat: `label=spam`, `proba_spam=0.82`

**Résultat attendu**: `label=non-spam`

**Gravité**: Moyenne (nuisance utilisateur, taux de faux-positifs)

**Hypothèse**: Coefficients trop élevés sur n-grammes `prize`, `claim`, manque de contexte métier

**Logs / Pièces jointes**: `reports/coeffs.png` (à générer), `metrics.json`

**Pistes de fix**:
- Enrichir le dataset avec des exemples de *ham* contenant ces mots (data augmentation).
- Ajuster la régularisation C de la LogReg + valider avec CV.
- Implémenter un seuil de décision > 0.6 au lieu du 0.5 par défaut.
