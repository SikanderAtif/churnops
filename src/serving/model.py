"""Load the exported model bundle and turn raw customer records into churn probabilities.

Reuses the training code (add_features, prepare_features) so serving applies
exactly the same transformations as the pipeline.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.preprocess import add_features
from src.features import for_catboost, prepare_features


class ChurnModel:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self.metadata = json.loads((model_dir / "metadata.json").read_text())
        self.spec = json.loads((model_dir / "feature_spec.json").read_text())
        self.framework = self.metadata["framework"]
        self.threshold = float(self.metadata["threshold"])
        self.version = f"{self.metadata['registered_model']}/v{self.metadata['registered_version']}"
        path = model_dir / self.metadata["model_file"]
        if self.framework == "catboost":
            from catboost import CatBoostClassifier

            self.model = CatBoostClassifier()
            self.model.load_model(str(path))
        elif self.framework == "lightgbm":
            self.model = joblib.load(path)
        else:
            raise ValueError(f"Unsupported framework: {self.framework}")

    def _to_frame(self, records: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(records)
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
        # A valid value the model never saw in training falls back to the training default.
        for col in self.spec["categorical_features"]:
            known = set(self.spec["categories"][col])
            df[col] = df[col].where(df[col].isin(known), self.spec["impute"][col])
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        # Same rule as training: first-month customers have been billed nothing yet.
        df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
        return add_features(df)

    def predict_proba(self, records: list[dict]) -> np.ndarray:
        X, _ = prepare_features(self._to_frame(records), self.spec)
        if self.framework == "catboost":
            X = for_catboost(X, self.spec)
        return self.model.predict_proba(X)[:, 1]

    def risk_level(self, p: float) -> str:
        if p >= self.threshold:
            return "high"
        return "medium" if p >= self.threshold / 2 else "low"
