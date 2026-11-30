"""Turnout-time model used by the Streamlit app.

Trains a gradient-boosted tree regressor on sentinel_dispatch_data.csv and explains
each prediction with SHAP (TreeExplainer gives exact Shapley values for tree models).
The notebook explores a Keras DNN on the same data; the app uses trees because they
train in seconds on startup and have exact, fast SHAP explanations.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import asin, cos, radians, sin, sqrt

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

CATEGORICAL = ["Incident_Type", "Unit_Type", "Weather_Index"]
NUMERIC = ["Priority", "hr_sin", "hr_cos"]
TARGET = "TurnoutTime_Seconds"

# Real Seattle Fire Department station locations (approximate).
STATIONS = [
    {"name": "Station 10 (Downtown)", "loc": (47.6011, -122.3285)},
    {"name": "Station 18 (Ballard)", "loc": (47.6683, -122.3772)},
    {"name": "Station 22 (Roanoke / Capitol Hill)", "loc": (47.6429, -122.3209)},
    {"name": "Station 28 (Rainier Valley)", "loc": (47.5487, -122.2765)},
]

# Approximate zip-code centroids used to place the incident on the map.
ZONES = {
    "98101 – Downtown": (47.6101, -122.3348),
    "98107 – Ballard": (47.6687, -122.3822),
    "98102 – Eastlake / Capitol Hill": (47.6349, -122.3238),
    "98118 – Rainier Valley": (47.5413, -122.2732),
}


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(radians, (*a, *b))
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * asin(sqrt(h))


def nearest_station(loc: tuple[float, float]) -> tuple[dict, float]:
    return min(((s, haversine_km(loc, s["loc"])) for s in STATIONS), key=lambda t: t[1])


def add_cyclical_hour(df: pd.DataFrame) -> pd.DataFrame:
    """Encode hour so 23:00 and 00:00 are close together."""
    df = df.copy()
    df["hr_sin"] = np.sin(2 * np.pi * df["Hour_of_Day"] / 24)
    df["hr_cos"] = np.cos(2 * np.pi * df["Hour_of_Day"] / 24)
    return df


@dataclass
class TurnoutModel:
    model: GradientBoostingRegressor
    columns: list[str]
    categories: dict[str, list[str]]
    mae: float
    baseline_mae: float
    explainer: object = None

    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_cyclical_hour(df)
        for col in CATEGORICAL:
            df[col] = pd.Categorical(df[col], categories=self.categories[col])
        X = pd.get_dummies(df[CATEGORICAL + NUMERIC], columns=CATEGORICAL, dtype=float)
        return X.reindex(columns=self.columns, fill_value=0.0)

    def predict(self, incident: dict) -> float:
        return float(self.model.predict(self.encode(pd.DataFrame([incident])))[0])

    def explain(self, incident: dict) -> tuple[float, dict[str, float]]:
        """Return (expected_value, SHAP contribution per original input feature)."""
        import shap

        if self.explainer is None:
            self.explainer = shap.TreeExplainer(self.model)
        X = self.encode(pd.DataFrame([incident]))
        values = self.explainer.shap_values(X)[0]
        # Sum one-hot / sin-cos columns back into the feature a dispatcher actually chose.
        grouped: dict[str, float] = {}
        for col, v in zip(self.columns, values):
            key = "Hour_of_Day" if col.startswith("hr_") else next((c for c in CATEGORICAL if col.startswith(c + "_")), col)
            grouped[key] = grouped.get(key, 0.0) + float(v)
        base = float(np.ravel(self.explainer.expected_value)[0])
        return base, grouped


def train(csv_path: str = "sentinel_dispatch_data.csv", seed: int = 42) -> TurnoutModel:
    df = pd.read_csv(csv_path)
    categories = {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL}

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=seed)
    tm = TurnoutModel(model=None, columns=[], categories=categories, mae=0.0, baseline_mae=0.0)
    X_train = add_cyclical_hour(train_df)
    for col in CATEGORICAL:
        X_train[col] = pd.Categorical(X_train[col], categories=categories[col])
    tm.columns = pd.get_dummies(X_train[CATEGORICAL + NUMERIC], columns=CATEGORICAL, dtype=float).columns.tolist()

    tm.model = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=seed)
    tm.model.fit(tm.encode(train_df), train_df[TARGET])

    preds = tm.model.predict(tm.encode(test_df))
    tm.mae = float(mean_absolute_error(test_df[TARGET], preds))
    tm.baseline_mae = float(mean_absolute_error(test_df[TARGET], np.full(len(test_df), train_df[TARGET].mean())))
    return tm


if __name__ == "__main__":
    m = train()
    print(f"Test MAE: {m.mae:.2f}s (predicting the mean would give {m.baseline_mae:.2f}s)")
    example = {"Incident_Type": "Medical", "Unit_Type": "Ambulance", "Priority": 1, "Weather_Index": "Storm", "Hour_of_Day": 17}
    print("Example:", example, "->", round(m.predict(example), 1), "s")
