"""Class balancing, model training, tuning and evaluation (paper Sections III-D, III-E, IV-D).

Leakage rules enforced here:
* the test split is made first, grouped so that identical email bodies never appear on
  both sides;
* SMOTE lives inside an imblearn Pipeline, so it is fit on training rows only (and only
  on the training folds during cross-validation);
* the test split is used once, after tuning.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

XGB_SEARCH_SPACE = {
    "clf__learning_rate": [0.03, 0.05, 0.1, 0.2],
    "clf__max_depth": [3, 4, 6, 8],
    "clf__n_estimators": [200, 400],
    "clf__min_child_weight": [1, 5],
    "clf__subsample": [0.8, 1.0],
    "clf__colsample_bytree": [0.8, 1.0],
    # The paper lists class weight among the tuned hyperparameters.
    "clf__scale_pos_weight": [0.8, 1.0, 1.25],
}


def grouped_split(y: np.ndarray, groups: np.ndarray, test_size: float = 0.2, seed: int = 42):
    """Stratified train/test split that keeps each duplicate group on one side."""
    n_splits = max(2, round(1 / test_size))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, test_idx = next(splitter.split(np.zeros(len(y)), y, groups))
    return train_idx, test_idx


def xgb(seed: int = 42, **params) -> XGBClassifier:
    return XGBClassifier(eval_metric="logloss", tree_method="hist", n_jobs=-1,
                         random_state=seed, **params)


def smote_pipeline(estimator, scale: bool = False, seed: int = 42) -> Pipeline:
    steps = [("smote", SMOTE(random_state=seed))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", estimator))
    return Pipeline(steps)


def tune_xgboost(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, n_iter: int = 15,
                 seed: int = 42) -> tuple[Pipeline, dict]:
    """Randomised search over learning rate, depth, class weight etc. with grouped 3-fold
    CV on the training split. SMOTE runs inside each training fold."""
    search = RandomizedSearchCV(
        smote_pipeline(xgb(seed), seed=seed),
        XGB_SEARCH_SPACE,
        n_iter=n_iter,
        scoring="f1_macro",
        cv=StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed),
        random_state=seed,
        n_jobs=1,
        refit=True,
    )
    search.fit(X, y, groups=groups)
    best = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    return search.best_estimator_, {"best_params": best, "cv_f1_macro": round(float(search.best_score_), 4)}


def baseline_models(seed: int = 42) -> dict[str, Pipeline]:
    """Conventional models the paper compares against (Section II): logistic regression,
    Random Forest and SVM, each with the same SMOTE-on-train-only setup."""
    return {
        "Logistic regression": smote_pipeline(LogisticRegression(max_iter=2000), scale=True, seed=seed),
        "Random Forest": smote_pipeline(
            RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed), seed=seed),
        "Linear SVM": smote_pipeline(LinearSVC(dual="auto", max_iter=5000, random_state=seed),
                                     scale=True, seed=seed),
        "XGBoost (default parameters)": smote_pipeline(xgb(seed), seed=seed),
    }


def _scores(model, X) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def evaluate(model, X: pd.DataFrame, y: np.ndarray) -> dict:
    pred = model.predict(X)
    scores = _scores(model, X)
    report = classification_report(y, pred, labels=[1, 0],
                                   target_names=["Phishing (1)", "Legitimate (0)"],
                                   output_dict=True, zero_division=0)
    return {
        "n_test": int(len(y)),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "f1_macro": round(float(f1_score(y, pred, average="macro")), 4),
        "roc_auc": round(float(roc_auc_score(y, scores)), 4) if scores is not None and len(set(y)) > 1 else None,
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "report": {k: ({m: round(float(v), 4) for m, v in val.items()} if isinstance(val, dict) else round(float(val), 4))
                   for k, val in report.items()},
    }


FEATURE_GROUPS = {
    "Keywords and urgency": ["keyword_suspicion", "keyword_count_subject", "keyword_count_body",
                             "subject_urgency", "body_urgency"],
    "Structure and URLs": ["subject_length", "body_length", "subject_hyperlink_count",
                           "body_hyperlink_count", "url_count", "url_suspicion"],
    "Sender domain": ["domain_suspicion", "sender_reputation", "domain_age_suspicion"],
    "Sending time": ["time_suspicion", "is_weekend"],
    "Sentiment": ["subject_sentiment", "body_sentiment"],
}


def ablation(X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, y_test: np.ndarray,
             seed: int = 42) -> dict:
    """Test-split performance of default XGBoost trained on one feature group at a time,
    and on all features minus that group. Shows how much each kind of evidence the
    paper describes actually carries."""
    results = {}
    for group, columns in FEATURE_GROUPS.items():
        cols = [c for c in columns if c in X_train.columns]
        if not cols:
            continue
        rest = [c for c in X_train.columns if c not in cols]
        only = smote_pipeline(xgb(seed), seed=seed).fit(X_train[cols], y_train)
        without = smote_pipeline(xgb(seed), seed=seed).fit(X_train[rest], y_train)
        results[group] = {
            "features": cols,
            "only_this_group": evaluate(only, X_test[cols], y_test),
            "all_except_this_group": evaluate(without, X_test[rest], y_test),
        }
    return results


def paper_protocol(X: pd.DataFrame, y: np.ndarray, seed: int = 42) -> dict:
    """Re-run of the evaluation used for the paper's Table V: SMOTE on the whole
    dataset, then a random 70/30 split, default XGBoost. Synthetic rows built from
    training emails end up in the test set and duplicates are split across sides,
    so this number is optimistic. Kept only to compare against the paper."""
    X_res, y_res = SMOTE(random_state=seed).fit_resample(X, y)
    X_tr, X_te, y_tr, y_te = train_test_split(X_res, y_res, test_size=0.3,
                                              random_state=seed, stratify=y_res)
    model = xgb(seed).fit(X_tr, y_tr)
    result = evaluate(model, X_te, np.asarray(y_te))
    result["synthetic_rows_added"] = int(len(y_res) - len(y))
    return result


# ------------------------------------------------------------------ text baseline

def _text_tokens(doc: str) -> list[str]:
    from .text import tokenize
    return tokenize(doc, "all")


def email_text(df: pd.DataFrame) -> pd.Series:
    return (df["subject"].astype(str) + "\n" + df["body"].astype(str)).reset_index(drop=True)


def text_baseline(seed: int = 42):
    """TF-IDF (word unigrams and bigrams, Hindi + English stop words removed) with
    class-balanced logistic regression: the standard bag-of-words text model the
    engineered features should be compared against."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline as SkPipeline
    return SkPipeline([
        ("tfidf", TfidfVectorizer(tokenizer=_text_tokens, lowercase=False, token_pattern=None,
                                  ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced", random_state=seed)),
    ])


TEXT_BASELINE_NAME = "TF-IDF + logistic regression (text only)"


# ------------------------------------------------------------------ cross-validation

SUMMARY_METRICS = ("accuracy", "f1_macro", "roc_auc", "phishing_recall", "legitimate_recall")


def _flat(metrics: dict) -> dict:
    return {
        "accuracy": metrics["accuracy"],
        "f1_macro": metrics["f1_macro"],
        "roc_auc": metrics["roc_auc"],
        "phishing_recall": metrics["report"]["Phishing (1)"]["recall"],
        "legitimate_recall": metrics["report"]["Legitimate (0)"]["recall"],
    }


def summarize_folds(folds: list[dict]) -> dict:
    out = {"folds": folds}
    for metric in SUMMARY_METRICS:
        values = np.array([f[metric] for f in folds if f[metric] is not None], dtype=float)
        out[metric] = {"mean": round(float(values.mean()), 4), "std": round(float(values.std(ddof=1)), 4)} \
            if len(values) > 1 else None
    return out


def cross_validate(df: pd.DataFrame, make_extractor, n_splits: int = 5, n_iter: int = 8,
                   seed: int = 42, include_baselines: bool = True, log=print) -> dict:
    """Grouped, stratified k-fold CV. In every fold: keywords are mined from the training
    folds, XGBoost is tuned by an inner grouped CV on the training folds only (nested CV),
    SMOTE touches training rows only, and every model is scored on the untouched fold."""
    y, groups = df["label"].to_numpy(), df["group"].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    per_model: dict[str, list[dict]] = {}
    for fold, (tr, te) in enumerate(splitter.split(np.zeros(len(y)), y, groups), 1):
        log(f"  fold {fold}/{n_splits}")
        train, test = df.iloc[tr], df.iloc[te]
        extractor = make_extractor().fit(train)
        X_tr, X_te = extractor.transform(train), extractor.transform(test)
        tuned, _ = tune_xgboost(X_tr, y[tr], groups[tr], n_iter=n_iter, seed=seed)
        per_model.setdefault("XGBoost (tuned) — proposed", []).append(_flat(evaluate(tuned, X_te, y[te])))
        if include_baselines:
            for name, model in baseline_models(seed).items():
                model.fit(X_tr, y[tr])
                per_model.setdefault(name, []).append(_flat(evaluate(model, X_te, y[te])))
            text_model = text_baseline(seed).fit(email_text(train), y[tr])
            per_model.setdefault(TEXT_BASELINE_NAME, []).append(
                _flat(evaluate(text_model, email_text(test), y[te])))
    return {"n_splits": n_splits, "inner_tuning_configs": n_iter,
            "models": {name: summarize_folds(folds) for name, folds in per_model.items()}}


# ------------------------------------------------------------------ cross-dataset

def cross_dataset(train_df: pd.DataFrame, test_df: pd.DataFrame, make_extractor, features: list[str],
                  seed: int = 42) -> dict:
    """Train on one dataset, test on a different one. Uses only features both datasets
    can provide, plus the text baseline. Measures generalisation to emails from another
    source, which a split within one dataset cannot."""
    y_tr, y_te = train_df["label"].to_numpy(), test_df["label"].to_numpy()
    extractor = make_extractor().fit(train_df)
    X_tr, X_te = extractor.transform(train_df)[features], extractor.transform(test_df)[features]
    xgb_model = smote_pipeline(xgb(seed), seed=seed).fit(X_tr, y_tr)
    text_model = text_baseline(seed).fit(email_text(train_df), y_tr)
    return {
        "train_rows": int(len(train_df)), "test_rows": int(len(test_df)), "features": features,
        "XGBoost on body-text features": evaluate(xgb_model, X_te, y_te),
        TEXT_BASELINE_NAME: evaluate(text_model, email_text(test_df), y_te),
    }
