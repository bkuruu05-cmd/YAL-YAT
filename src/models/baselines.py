import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb


class MajorityClassifier(BaseEstimator, ClassifierMixin):
    """Her zaman eğitim kümesindeki baskın sınıfı tahmin eder."""
    def fit(self, X, y):
        self.majority_class_ = int(np.round(np.mean(y)))
        self.prob_ = float(np.mean(y))
        self.classes_ = np.array([0, 1])
        return self
        
    def predict(self, X):
        return np.full(len(X), self.majority_class_)
        
    def predict_proba(self, X):
        prob_1 = self.prob_
        prob_0 = 1.0 - prob_1
        return np.column_stack([np.full(len(X), prob_0), np.full(len(X), prob_1)])


class PersistenceClassifier(BaseEstimator, ClassifierMixin):
    """
    D-1 aynı saatteki yönü (direction_snapshot_lag_1d) referans alır.
    Eğer 1 gün önceki o saat YAL ise YAL, YAT ise YAT tahmin eder.
    """
    def __init__(self, lag_col="direction_snapshot_lag_1d"):
        self.lag_col = lag_col
        self.classes_ = np.array([0, 1])
        
    def fit(self, X, y):
        self.default_prob_ = float(np.mean(y))
        return self
        
    def predict(self, X):
        if isinstance(X, pd.DataFrame) and self.lag_col in X.columns:
            preds = (X[self.lag_col] == "YAL").astype(int).values
            return preds
        return np.full(len(X), int(self.default_prob_ >= 0.5))
        
    def predict_proba(self, X):
        preds = self.predict(X)
        prob_1 = np.where(preds == 1, 0.85, 0.15)
        prob_0 = 1.0 - prob_1
        return np.column_stack([prob_0, prob_1])


def get_models(pos_weight=1.0):
    """
    Aşamalı model mimarisi:
    1. Majority Class
    2. Persistence Benchmark
    3. Logistic Regression (Scaled)
    4. Random Forest
    5. XGBoost
    6. LightGBM
    """
    models = {
        "Majority Class": MajorityClassifier(),
        "Persistence": PersistenceClassifier(),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced", random_state=42))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            random_state=42,
            verbose=-1,
            n_jobs=-1
        )
    }
    return models
