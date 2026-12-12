"""SHAP explanations, cumulative suspicion score and suspicion levels
(paper Sections III-F, III-G, IV-C).

The cumulative suspicion score is the sum of an email's SHAP values. For a tree model
this equals the model's log-odds output minus the explainer's base value, so the
three levels are bands of the model's own confidence, broken down per feature.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

# Thresholds on the summed SHAP values (log-odds units), carried over from the
# original notebook: > 2 highly suspicious, > 0 medium suspicious, else less suspicious.
DEFAULT_THRESHOLDS = (0.0, 2.0)
LEVELS = ["less suspicious", "medium suspicious", "highly suspicious"]


def booster_of(model):
    """The fitted XGBoost classifier inside an imblearn Pipeline (or the model itself)."""
    return model.named_steps["clf"] if hasattr(model, "named_steps") else model


def shap_values(model, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    explainer = shap.TreeExplainer(booster_of(model))
    values = explainer.shap_values(X)
    return pd.DataFrame(values, columns=X.columns, index=X.index), float(np.ravel(explainer.expected_value)[0])


def suspicion_level(score: float, thresholds=DEFAULT_THRESHOLDS) -> str:
    low, high = thresholds
    if score > high:
        return LEVELS[2]
    if score > low:
        return LEVELS[1]
    return LEVELS[0]


def suspicion_table(model, X: pd.DataFrame, thresholds=DEFAULT_THRESHOLDS, top_k: int = 3) -> pd.DataFrame:
    """Per-email probability, cumulative SHAP suspicion score, level and top drivers."""
    values, base = shap_values(model, X)
    score = values.sum(axis=1)
    out = pd.DataFrame(index=X.index)
    out["probability"] = booster_of(model).predict_proba(X)[:, 1]
    out["prediction"] = (out["probability"] >= 0.5).astype(int)
    out["suspicion_score"] = score
    out["suspicion_level"] = score.map(lambda s: suspicion_level(s, thresholds))
    out["top_contributors"] = [
        ", ".join(f"{name} ({val:+.2f})" for name, val in row.sort_values(key=np.abs, ascending=False).head(top_k).items())
        for _, row in values.iterrows()
    ]
    out.attrs["base_value"] = base
    return out


def global_importance(model, X: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP| per feature, plus the mean signed SHAP (direction of the push)."""
    values, _ = shap_values(model, X)
    table = pd.DataFrame({
        "mean_abs_shap": values.abs().mean(),
        "mean_shap": values.mean(),
    }).sort_values("mean_abs_shap", ascending=False)
    return table


def save_shap_plots(model, X: pd.DataFrame, path_prefix: str, title: str) -> list[str]:
    explainer = shap.TreeExplainer(booster_of(model))
    explanation = explainer(X)
    paths = []
    for kind in ("beeswarm", "bar"):
        plt.figure()
        if kind == "beeswarm":
            shap.plots.beeswarm(explanation, max_display=15, show=False)
        else:
            shap.plots.bar(explanation, max_display=15, show=False)
        plt.title(f"{title}: SHAP {kind}")
        plt.tight_layout()
        path = f"{path_prefix}_shap_{kind}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close("all")
        paths.append(path)
    return paths
