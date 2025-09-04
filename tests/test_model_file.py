import os

def test_model_exists():
    assert os.path.exists("model.pkl"), "Le fichier model.pkl devrait exister après l'entraînement. Exécutez `make train`."
