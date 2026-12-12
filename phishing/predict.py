"""Prediction and output generation for a single email (paper Section III-G)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .explain import DEFAULT_THRESHOLDS, suspicion_table
from .features import FeatureExtractor
from .text import detect_language

# The four evaluation emails from the paper's Table I.
PAPER_SAMPLE_EMAILS = [
    {
        "type": "Hindi phishing",
        "sender": "उदाहरण@फ्रीइनाम.win",
        "receiver": "user@gmail.com",
        "date": "2025-06-18 03:00:00",
        "subject": "अभी अपना इनाम प्राप्त करें!",
        "body": "यहाँ क्लिक करें और अपना खाता सत्यापित करें ताकि आप बड़ा इनाम जीत सकें!",
        "urls": "http://फ्रीइनाम.win/claim",
    },
    {
        "type": "Hindi legitimate",
        "sender": "support@statebankofindia.com",
        "receiver": "user@gmail.com",
        "date": "2025-06-18 11:30:00",
        "subject": "आपके खाते की मासिक सूचना",
        "body": "प्रिय ग्राहक, आपके खाते का बैलेंस और लेन-देन का सारांश संलग्न है। किसी लिंक पर क्लिक करने की आवश्यकता नहीं है।",
        "urls": "",
    },
    {
        "type": "English phishing",
        "sender": "winner@lotteryfree.com",
        "receiver": "user@gmail.com",
        "date": "2025-06-18 02:00:00",
        "subject": "You have won a prize!",
        "body": "Click here to claim your free lottery reward now!",
        "urls": "http://lotteryfree.com/claim",
    },
    {
        "type": "English legitimate",
        "sender": "support@chase.com",
        "receiver": "user@gmail.com",
        "date": "2025-06-18 10:00:00",
        "subject": "Your monthly account statement",
        "body": "Dear Customer, your account summary is attached. No action is required.",
        "urls": "",
    },
]


@dataclass
class TrainedModel:
    name: str
    extractor: FeatureExtractor
    model: object  # imblearn Pipeline ending in XGBClassifier
    thresholds: tuple[float, float] = DEFAULT_THRESHOLDS


def featurize(emails: list[dict], extractor: FeatureExtractor) -> pd.DataFrame:
    frame = pd.DataFrame(emails).copy()
    if "language" not in frame:
        frame["language"] = [detect_language(s, b) for s, b in zip(frame["subject"], frame["body"])]
    for col in ["sender", "receiver", "subject", "body", "urls"]:
        frame[col] = frame[col].fillna("").astype(str) if col in frame else ""
    if "date" not in frame:
        frame["date"] = None
    return extractor.transform(frame)


def predict_emails(emails: list[dict], trained: TrainedModel) -> pd.DataFrame:
    """Features, phishing prediction, probability, cumulative SHAP suspicion score,
    suspicion level and the top contributing features for each email."""
    X = featurize(emails, trained.extractor)
    return X.join(suspicion_table(trained.model, X, trained.thresholds))


def predict_email(email: dict, trained: TrainedModel) -> dict:
    return predict_emails([email], trained).iloc[0].to_dict()
