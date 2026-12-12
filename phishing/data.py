"""Load the Hindi and English datasets into one schema (paper Section III-A)."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

SCHEMA = ["sender", "receiver", "date", "subject", "body", "urls", "label", "language"]
DATASET_FILES = {
    "en": "Cleaned_English_Dataset.xlsx",
    "hi": "hindi_emails_merged.xlsx",
}
LABEL_MAP = {
    "spam": 1, "phishing": 1, "phishing email": 1, "1": 1, 1: 1, True: 1,
    "ham": 0, "legitimate": 0, "safe": 0, "safe email": 0, "0": 0, 0: 0, False: 0,
}


def resolve_data_dir(data_dir: str | os.PathLike | None = None) -> Path:
    """CLI argument, then PROJECT_DATA_DIR, then <repo>/data."""
    if data_dir:
        return Path(data_dir).expanduser().resolve()
    env = os.environ.get("PROJECT_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (Path(__file__).resolve().parent.parent / "data").resolve()


def standardize(df: pd.DataFrame, language: str) -> tuple[pd.DataFrame, dict]:
    """Map a raw dataset onto SCHEMA and report what was cleaned."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in ["sender", "subject", "body", "label"] if c not in df.columns]
    if missing:
        raise ValueError(f"{language} dataset is missing required columns: {missing}")
    for col in ["receiver", "date", "urls"]:
        if col not in df.columns:
            df[col] = None

    raw_labels = df["label"].map(lambda v: v.strip().lower() if isinstance(v, str) else v)
    labels = raw_labels.map(LABEL_MAP)
    unmapped = raw_labels[labels.isna()].unique().tolist()
    if unmapped:
        raise ValueError(f"{language} dataset has unrecognised labels: {unmapped[:10]}")

    report = {
        "rows_raw": int(len(df)),
        "missing_body": int(df["body"].isna().sum()),
        "label_values_raw": {str(k): int(v) for k, v in raw_labels.value_counts().items()},
    }
    df["label"] = labels.astype(int)
    df["language"] = language
    for col in ["sender", "receiver", "subject", "body", "urls"]:
        df[col] = df[col].where(df[col].notna(), "").astype(str)
    df["date"] = df["date"].where(df["date"].notna(), None)
    df = df[SCHEMA]

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    report["exact_duplicates_removed"] = int(before - len(df))
    report["rows"] = int(len(df))
    report["label_counts"] = {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()}
    return df, report


def load_datasets(data_dir: str | os.PathLike | None = None) -> tuple[dict[str, pd.DataFrame], dict]:
    """Load whichever of the two datasets are present. Returns ({lang: df}, report)."""
    directory = resolve_data_dir(data_dir)
    frames, report = {}, {"data_dir": str(directory), "languages": {}}
    for language, filename in DATASET_FILES.items():
        path = directory / filename
        if not path.is_file():
            report["languages"][language] = {"status": f"missing: {filename}"}
            continue
        raw = pd.read_excel(path) if path.suffix in {".xlsx", ".xls"} else pd.read_csv(path)
        frames[language], info = standardize(raw, language)
        info["status"] = "loaded"
        report["languages"][language] = info
    return frames, report


MAX_TEXT_CHARS = 50_000


def load_external_text_dataset(path: str | os.PathLike, language: str = "en") -> tuple[pd.DataFrame, dict]:
    """A second, independent dataset used only to test generalisation, for example a
    two-column CSV of email text and type ('Phishing Email' / 'Safe Email'). It has no
    sender, date, subject or URL fields, so only body-text features are informative.

    Drops empty texts (including the literal placeholder 'empty') and texts that appear
    under both labels; truncates very long texts to MAX_TEXT_CHARS."""
    path = Path(path)
    raw = pd.read_csv(path) if path.suffix == ".csv" else pd.read_excel(path)
    cols = {c.lower().strip(): c for c in raw.columns}
    text_col = next((cols[c] for c in ("email text", "text", "body") if c in cols), None)
    label_col = next((cols[c] for c in ("email type", "label", "type") if c in cols), None)
    if text_col is None or label_col is None:
        raise ValueError(f"{path.name}: expected a text column and a label column, found {list(raw.columns)}")
    text = raw[text_col].fillna("").astype(str)
    usable = ~text.str.strip().str.lower().isin(["", "empty", "nan"])
    frame = pd.DataFrame({"sender": "", "subject": "", "body": text, "label": raw[label_col]})[usable]
    conflicting = frame.groupby("body")["label"].transform("nunique") > 1
    truncated = int((frame["body"].str.len() > MAX_TEXT_CHARS).sum())
    frame = frame[~conflicting]
    frame["body"] = frame["body"].str.slice(0, MAX_TEXT_CHARS)
    df, report = standardize(frame, language)
    report.update({
        "source_rows": int(len(raw)),
        "empty_texts_removed": int((~usable).sum()),
        "conflicting_label_rows_removed": int(conflicting.sum()),
        "texts_truncated": truncated,
        "file": path.name,
    })
    return df, report


_DIGITS = re.compile(r"\d+")
_SPACE = re.compile(r"\s+")


def duplicate_groups(df: pd.DataFrame) -> pd.Series:
    """Group key for leakage-safe splitting: identical bodies (after lowercasing,
    collapsing whitespace and masking digits) must stay on one side of the split.
    Empty bodies fall back to the subject so they are not lumped into one group."""
    def key(row) -> str:
        body = _SPACE.sub(" ", _DIGITS.sub("0", row["body"].lower())).strip()
        if not body:
            body = "subject:" + _SPACE.sub(" ", row["subject"].lower()).strip()
        return f"{row['language']}|{body}"
    return df.apply(key, axis=1)
