import os, json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor
import joblib

DATA = "data/real_estate.csv"
os.makedirs("real-estate-ai/reports", exist_ok=True)

def load_or_synth():
    if os.path.exists(DATA):
        return pd.read_csv(DATA)
    # synth dataset
    rng = np.random.default_rng(42)
    n = 800
    df = pd.DataFrame({
        "surface": rng.normal(60, 20, n).clip(15, 250),
        "rooms": rng.integers(1, 6, n),
        "city": rng.choice(["Paris","Lyon","Marseille","Lille"], n),
        "year": rng.integers(1900, 2022, n),
        "floor": rng.integers(0, 8, n),
    })
    base_price = {"Paris": 11000, "Lyon": 6000, "Marseille": 4200, "Lille": 5000}
    df["price"] = (df["surface"]*(df["city"].map(base_price))
                   * (1 + 0.02*(df["rooms"]-3)) * (1 + 0.01*df["floor"])
                   * (1 - 0.0005*(2022 - df["year"]).clip(0,100))
                   + rng.normal(0, 20000, n))
    return df

def main():
    df = load_or_synth()
    y = df["price"]
    X = df.drop(columns=["price"])

    num = ["surface","rooms","year","floor"]
    cat = ["city"]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat)
    ])
    model = Pipeline([("pre", pre), ("reg", GradientBoostingRegressor(random_state=42))])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    mae = mean_absolute_error(yte, pred)
    r2 = r2_score(yte, pred)
    metrics = {"mae": float(mae), "r2": float(r2), "n_test": int(len(yte))}
    with open("real-estate-ai/metrics.json","w") as f:
        json.dump(metrics, f, indent=2)
    joblib.dump(model, "real-estate-ai/model.pkl")
    print(metrics)

if __name__ == "__main__":
    main()
