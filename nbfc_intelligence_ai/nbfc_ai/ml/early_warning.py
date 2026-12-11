"""Early warning: deterministic rule score (always available) + optional ML model
trained ONLY on user-supplied labelled history. No fabricated metrics.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["dpd", "overdue_ratio", "late_payments_12m", "bounces_12m", "ltv", "leverage",
            "credit_decline_pct", "restructured_count", "emi_to_income", "sector_stress"]
# Columns that must never be features: they encode the outcome (leakage safeguard)
LEAKY = {"default_flag", "npa_flag", "written_off", "future_dpd", "stage3"}


def rule_score(df: pd.DataFrame) -> pd.DataFrame:
    """Transparent 0-100 score. Weights are policy parameters, not fitted values."""
    d = df.copy()
    c = {
        "Overdue / DPD": np.clip(d["dpd"] / 90, 0, 1) * 30,
        "Repeated delays": np.clip(d["late_payments_12m"] / 6, 0, 1) * 15,
        "Cheque/NACH returns": np.clip(d["bounces_12m"] / 3, 0, 1) * 15,
        "Collateral coverage": np.clip((d["ltv"] - 0.6) / 0.6, 0, 1) * 10,
        "Leverage": np.clip((d["leverage"] - 2) / 4, 0, 1) * 10,
        "Declining account credits": np.clip(d["credit_decline_pct"] / 50, 0, 1) * 10,
        "Restructuring requests": np.clip(d["restructured_count"] / 2, 0, 1) * 10,
    }
    comp = pd.DataFrame(c)
    d["risk_score"] = comp.sum(axis=1).round(1)
    d["risk_band"] = pd.cut(d["risk_score"], [-1, 25, 50, 75, 101], labels=["Low", "Medium", "High", "Critical"])
    d["top_drivers"] = comp.apply(lambda r: ", ".join(f"{k} ({v:.0f})" for k, v in r.nlargest(3).items() if v > 0), axis=1)
    d["needs_immediate_review"] = (d["risk_score"] >= 60) | (d["dpd"] >= 60) | (d["bounces_12m"] >= 2)
    d["potentially_stressed"] = (d["dpd"].between(1, 89)) | (d["late_payments_12m"] >= 3)
    return d


def anomaly_flags(df: pd.DataFrame, contamination: float = 0.05) -> pd.Series:
    X = df[FEATURES].fillna(0)
    iso = IsolationForest(contamination=contamination, random_state=0).fit(X)
    return pd.Series(iso.predict(X) == -1, index=df.index, name="anomaly")


@dataclass
class TrainedModel:
    name: str
    pipeline: object
    metrics: dict
    features: list
    medians: pd.Series
    importance: pd.Series
    note: str


def train(df: pd.DataFrame, target: str = "default_flag", model: str = "gradient_boosting",
          test_size: float = 0.25, seed: int = 42) -> TrainedModel:
    """Train on user-supplied labelled history with a held-out test split."""
    if target not in df:
        raise ValueError(f"Labelled data needs a '{target}' column (observed outcome).")
    feats = [f for f in FEATURES if f in df and f not in LEAKY]
    d = df.dropna(subset=[target])
    y = d[target].astype(int)
    if y.nunique() < 2 or y.sum() < 10 or (len(y) - y.sum()) < 10:
        raise ValueError("Need at least 10 defaults and 10 non-defaults to train and validate.")
    med = d[feats].median()
    X = d[feats].fillna(med)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    if model == "logistic":
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    elif model == "random_forest":
        pipe = RandomForestClassifier(300, random_state=seed, class_weight="balanced", min_samples_leaf=3)
    elif model == "xgboost":
        from xgboost import XGBClassifier
        pipe = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, eval_metric="logloss",
                             random_state=seed)
    else:
        pipe = GradientBoostingClassifier(random_state=seed)
    pipe.fit(Xtr, ytr)
    p = pipe.predict_proba(Xte)[:, 1]
    pred = (p >= 0.5).astype(int)
    metrics = {"model": model, "train_size": len(Xtr), "test_size": len(Xte),
               "test_defaults": int(yte.sum()), "precision": precision_score(yte, pred, zero_division=0),
               "recall": recall_score(yte, pred, zero_division=0), "f1": f1_score(yte, pred, zero_division=0),
               "roc_auc": roc_auc_score(yte, p), "confusion_matrix": confusion_matrix(yte, pred).tolist(),
               "threshold": 0.5}
    from sklearn.pipeline import Pipeline
    last = pipe[-1] if isinstance(pipe, Pipeline) else pipe
    if hasattr(last, "coef_"):
        imp = pd.Series(np.abs(last.coef_[0]), index=feats)
    else:
        imp = pd.Series(last.feature_importances_, index=feats)
    return TrainedModel(model, pipe, metrics, feats, med, imp.sort_values(ascending=False),
                        "Metrics are on a held-out split of the supplied data only; they do not "
                        "guarantee future performance. Check for drift and recalibrate periodically.")


def predict_with_explanations(m: TrainedModel, df: pd.DataFrame) -> pd.DataFrame:
    """PD estimate + per-account explanation by feature neutralisation (replace with median)."""
    X = df[m.features].fillna(m.medians)
    pd_hat = m.pipeline.predict_proba(X)[:, 1]
    expl = []
    for k in range(len(X)):
        row = X.iloc[[k]]
        deltas = {}
        for f in m.features:
            r2 = row.copy()
            r2[f] = m.medians[f]
            deltas[f] = pd_hat[k] - m.pipeline.predict_proba(r2)[:, 1][0]
        top = sorted(deltas.items(), key=lambda kv: -abs(kv[1]))[:3]
        expl.append(", ".join(f"{f} ({'+' if v > 0 else ''}{100 * v:.1f}pp)" for f, v in top))
    out = df.copy()
    out["model_pd"] = pd_hat
    out["model_explanation"] = expl
    out["prediction_type"] = "Model estimate (not an observed default)"
    return out
