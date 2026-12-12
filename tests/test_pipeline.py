import numpy as np
import pandas as pd
import pytest

from phishing import modeling
from phishing.data import duplicate_groups, standardize
from phishing.explain import suspicion_level
from phishing.features import (FeatureExtractor, KeywordMiner, domain_suspicion, extract_domain,
                               sender_reputation, time_features, url_suspicion)
from phishing.predict import PAPER_SAMPLE_EMAILS, TrainedModel, predict_emails
from phishing.text import count_terms, detect_language, normalize_text, tokenize


def test_hindi_tokens_keep_vowel_signs():
    assert tokenize("खाता सत्यापित करें।", "hi", remove_stop_words=False) == ["खाता", "सत्यापित", "करें"]


def test_stop_words_and_punctuation_removed():
    assert tokenize("Click HERE, to verify the account!!", "en") == ["click", "verify", "account"]
    assert "के" not in tokenize("बैंक के खाते", "hi")


def test_unicode_normalisation_and_zero_width():
    assert normalize_text("क‍लिक") == normalize_text("कलिक")


def test_phrase_matching():
    tokens = tokenize("यहाँ क्लिक करें और खाता सत्यापित करें", "hi", remove_stop_words=False)
    assert count_terms(tokens, ["यहाँ क्लिक करें", "सत्यापित करें", "पासवर्ड"]) == 2


def test_language_detection():
    assert detect_language("अभी इनाम प्राप्त करो") == "hi"
    assert detect_language("You won a prize") == "en"


@pytest.mark.parametrize("domain,expected", [
    ("gmail.com", 0.0), ("dept.gov.in", 0.0), ("freemoney.win", 2.0), ("shop.ru", 2.0),
    ("कृत्रिम.win", 2.0), ("192.168.1.4", 2.0), ("chase.com", 1.0),
])
def test_domain_suspicion(domain, expected):
    assert domain_suspicion(domain) == expected


def test_sender_reputation_flags_lure_words():
    assert sender_reputation("lotteryfree.com") > sender_reputation("chase.com")
    assert extract_domain("Winner <winner@LotteryFree.com>") == "lotteryfree.com"


def test_time_features():
    assert time_features("2025-06-18 03:00:00") == (1.0, 0.0)
    assert time_features("2025-06-18 11:30:00") == (0.0, 0.0)
    assert time_features("Sat, 21 Jun 2025 20:15:00 +0530") == (0.5, 1.0)
    assert time_features(None) == (0.0, 0.0)


def test_url_suspicion():
    assert url_suspicion([]) == 0.0
    assert url_suspicion(["https://www.gov.in/services"]) == 0.5
    assert url_suspicion(["http://फ्रीइनाम.win/claim"]) == 1.0
    assert url_suspicion(["http://bit.ly/abc"]) == 1.0


def test_keyword_miner_prefers_phishing_words():
    tokens = [["prize", "claim"]] * 30 + [["meeting", "agenda"]] * 30
    labels = np.array([1] * 30 + [0] * 30)
    miner = KeywordMiner(min_docs=5).fit(tokens, labels, "en")
    assert set(miner.keywords_["en"]) == {"prize", "claim"}


def test_standardize_maps_spam_ham():
    raw = pd.DataFrame({"sender": ["a@b.com", "c@d.com"], "subject": ["x", "y"], "body": ["1", "2"],
                        "label": ["spam", "ham"]})
    df, report = standardize(raw, "hi")
    assert df["label"].tolist() == [1, 0]
    assert report["rows"] == 2


def _toy_dataset(n=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        phishing = i % 2
        rows.append({
            "sender": f"user{i}@{'prize-win.xyz' if phishing else 'company.com'}",
            "receiver": "me@gmail.com",
            "date": f"2025-06-{1 + i % 28:02d} {'02' if phishing else '11'}:00:00",
            "subject": ("Claim your prize now" if phishing else "Weekly meeting notes") + f" {rng.integers(1e6)}",
            # distinct words, not digits: duplicate_groups masks digits
            "body": ("Click to verify your account" if phishing else "Agenda attached for review")
                    + f" ref{chr(97 + i % 26)}{chr(97 + (i // 26) % 26)}",
            "urls": "http://prize-win.xyz/claim" if phishing else "",
            "label": phishing,
            "language": "en",
        })
    df = pd.DataFrame(rows)
    df["group"] = duplicate_groups(df)
    return df


def test_grouped_split_keeps_duplicates_together():
    df = _toy_dataset()
    df.loc[:20, "body"] = "same body"
    groups = duplicate_groups(df).to_numpy()
    train, test = modeling.grouped_split(df["label"].to_numpy(), groups, 0.2)
    assert not set(groups[train]) & set(groups[test])


def test_end_to_end_prediction_output():
    df = _toy_dataset()
    extractor = FeatureExtractor().fit(df)
    X, y = extractor.transform(df), df["label"].to_numpy()
    model = modeling.smote_pipeline(modeling.xgb(n_estimators=20)).fit(X, y)
    out = predict_emails(PAPER_SAMPLE_EMAILS, TrainedModel("toy", extractor, model))
    assert len(out) == 4
    assert {"probability", "suspicion_score", "suspicion_level", "top_contributors"} <= set(out.columns)
    assert out["suspicion_level"].isin(["less suspicious", "medium suspicious", "highly suspicious"]).all()


def test_suspicion_level_thresholds():
    assert suspicion_level(-0.5) == "less suspicious"
    assert suspicion_level(1.0) == "medium suspicious"
    assert suspicion_level(2.5) == "highly suspicious"


def test_external_loader_drops_empty_and_conflicting(tmp_path):
    from phishing.data import load_external_text_dataset
    csv = tmp_path / "ext.csv"
    pd.DataFrame({
        "Email Text": ["win a prize now", "empty", "", "same text", "same text", "meeting at noon"],
        "Email Type": ["Phishing Email", "Safe Email", "Safe Email", "Phishing Email", "Safe Email", "Safe Email"],
    }).to_csv(csv)
    df, report = load_external_text_dataset(csv)
    assert df["body"].tolist() == ["win a prize now", "meeting at noon"]
    assert df["label"].tolist() == [1, 0]
    assert report["empty_texts_removed"] == 2 and report["conflicting_label_rows_removed"] == 2


def test_cross_validation_and_text_baseline_run():
    df = _toy_dataset(120)
    cv = modeling.cross_validate(df, FeatureExtractor, n_splits=3, n_iter=2, log=lambda *_: None)
    assert modeling.TEXT_BASELINE_NAME in cv["models"]
    acc = cv["models"]["XGBoost (tuned) — proposed"]["accuracy"]
    assert 0 <= acc["mean"] <= 1 and len(cv["models"]["Random Forest"]["folds"]) == 3


def test_cross_dataset_uses_only_shared_features():
    from phishing.features import BODY_TEXT_FEATURES
    a, b = _toy_dataset(80, seed=1), _toy_dataset(80, seed=2)
    res = modeling.cross_dataset(a, b, FeatureExtractor, BODY_TEXT_FEATURES)
    assert res["features"] == BODY_TEXT_FEATURES and res["test_rows"] == 80
