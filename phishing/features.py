"""Feature engineering (paper Section III-C).

Every feature named in the paper is produced here under a single schema shared by
Hindi and English:

* domain-based: domain suspicion (dubious TLDs such as .ru/.cn/.win), sender
  reputation, and optional domain age from WHOIS
* keyword-based: seed + data-mined phishing keywords in Hindi and English
* structural: subject/body length, hyperlink counts, URL count and URL suspicion
* temporal: time-of-day suspicion and weekend sending
* sentiment and urgency: TextBlob polarity (English) and an urgency lexicon (both)

Keywords are mined from the training split only (``fit``), then applied to any split
(``transform``), so test emails never influence the vocabulary.
"""

from __future__ import annotations

import ipaddress
import json
import math
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from dateutil import parser as date_parser

from .text import SEED_KEYWORDS, URGENCY_TERMS, URL_RE, count_terms, tokenize

TRUSTED_PROVIDERS = frozenset(
    {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "live.com", "icloud.com",
     "rediffmail.com", "protonmail.com"}
)
TRUSTED_SUFFIXES = (".gov", ".gov.in", ".nic.in", ".edu", ".ac.in", ".edu.in", ".mil")
SUSPICIOUS_TLDS = frozenset(
    {"ru", "cn", "win", "gift", "xyz", "top", "icu", "info", "tk", "ml", "ga", "cf", "gq",
     "loan", "click", "link", "work", "buzz", "rest", "zip", "mov", "bid", "date", "racing",
     "review", "stream", "download", "country", "kim", "men", "party", "science", "trade"}
)
URL_SHORTENERS = frozenset(
    {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "cutt.ly", "rb.gy"}
)
LURE_WORDS = ("free", "win", "prize", "lottery", "bonus", "reward", "secure", "verify",
              "login", "update", "gift", "claim", "offer")

FEATURES = [
    "domain_suspicion",
    "sender_reputation",
    "time_suspicion",
    "is_weekend",
    "keyword_suspicion",
    "keyword_count_subject",
    "keyword_count_body",
    "subject_urgency",
    "body_urgency",
    "subject_length",
    "body_length",
    "subject_hyperlink_count",
    "body_hyperlink_count",
    "url_count",
    "url_suspicion",
    "subject_sentiment",
    "body_sentiment",
    "is_hindi",
]
DOMAIN_AGE_FEATURE = "domain_age_suspicion"
# Features computable from the body text alone, for datasets without sender, date,
# subject or URL fields (used for the cross-dataset test).
BODY_TEXT_FEATURES = [
    "keyword_suspicion", "keyword_count_body", "body_urgency", "body_length",
    "body_hyperlink_count", "url_count", "url_suspicion", "body_sentiment",
]


# ---------------------------------------------------------------- domain features

def extract_domain(sender: str) -> str:
    sender = str(sender).strip().strip("<>").lower()
    if "@" not in sender:
        return "unknown"
    domain = sender.rsplit("@", 1)[-1].strip(" >.;,")
    return domain or "unknown"


def _tld(domain: str) -> str:
    return domain.rsplit(".", 1)[-1] if "." in domain else ""


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def is_trusted_domain(domain: str) -> bool:
    return domain in TRUSTED_PROVIDERS or domain.endswith(TRUSTED_SUFFIXES)


def domain_suspicion(domain: str) -> float:
    """0 = trusted provider/institution, 2 = dubious TLD, IP literal or non-ASCII
    (internationalised) domain, 1 = everything else."""
    if domain == "unknown":
        return 1.0
    if is_trusted_domain(domain):
        return 0.0
    if _tld(domain) in SUSPICIOUS_TLDS or _is_ip(domain) or not domain.isascii() \
            or domain.startswith("xn--") or ".xn--" in domain:
        return 2.0
    return 1.0


def sender_reputation(domain: str) -> float:
    """Domain trust score in [0, 1]; higher is less trustworthy. Starts neutral (0.5)
    and adds lexical red flags: digits, hyphens, very long names, lure words."""
    if domain == "unknown":
        return 0.5
    if is_trusted_domain(domain):
        return 0.0
    if domain_suspicion(domain) == 2.0:
        return 1.0
    name = domain.rsplit(".", 1)[0]
    score = 0.5
    score += 0.1 * any(ch.isdigit() for ch in name)
    score += 0.1 * ("-" in name)
    score += 0.1 * (len(name) > 20)
    score += 0.2 * any(word in name for word in LURE_WORDS)
    return round(min(score, 1.0), 2)


class DomainAgeLookup:
    """Optional WHOIS domain age (needs network). Results are cached on disk so a
    rerun does not query the same domains again."""

    def __init__(self, cache_path: str | Path):
        self.cache_path = Path(cache_path)
        self.cache: dict[str, float | None] = {}
        if self.cache_path.is_file():
            self.cache = json.loads(self.cache_path.read_text())

    def age_months(self, domain: str) -> float | None:
        if domain in self.cache:
            return self.cache[domain]
        age = None
        if domain != "unknown" and domain.isascii():
            try:
                import whois  # python-whois
                created = whois.whois(domain).creation_date
                if isinstance(created, list):
                    created = min(created)
                if created is not None:
                    if created.tzinfo is None:
                        created = created.replace(tzinfo=timezone.utc)
                    age = (datetime.now(timezone.utc) - created).days / 30.44
            except Exception:
                age = None
        self.cache[domain] = age
        return age

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False, indent=0))

    @staticmethod
    def suspicion(age_months: float | None) -> float:
        """< 6 months: 1 (recently registered), 6-12 months: 0.5, older: 0, unknown: 0.5."""
        if age_months is None:
            return 0.5
        if age_months < 6:
            return 1.0
        if age_months < 12:
            return 0.5
        return 0.0


# ---------------------------------------------------------------- time features

@lru_cache(maxsize=200_000)
def _parse_date(value: str):
    try:
        return date_parser.parse(value, fuzzy=True)
    except (ValueError, OverflowError, TypeError):
        return None


def time_features(value) -> tuple[float, float]:
    """(time_suspicion, is_weekend) from the sender's local time.
    Business hours 09-18 -> 0, 06-08 or 19-21 -> 0.5, 22-05 -> 1. Unparseable -> (0, 0)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0.0, 0.0
    parsed = value if isinstance(value, datetime) else _parse_date(str(value))
    if parsed is None:
        return 0.0, 0.0
    hour = parsed.hour
    if 9 <= hour <= 18:
        suspicion = 0.0
    elif 6 <= hour <= 8 or 19 <= hour <= 21:
        suspicion = 0.5
    else:
        suspicion = 1.0
    return suspicion, float(parsed.weekday() >= 5)


# ---------------------------------------------------------------- URL features

def extract_urls(*texts: str) -> list[str]:
    urls: list[str] = []
    for text in texts:
        for url in URL_RE.findall(str(text)):
            url = url.rstrip(".,;:!?'\"")
            if url not in urls:
                urls.append(url)
    return urls


def count_hyperlinks(text: str) -> int:
    return len(URL_RE.findall(str(text)))


def url_suspicion(urls: list[str]) -> float:
    """0 = no URL, 0.5 = URL present, 1 = URL with a dubious TLD, IP host,
    non-ASCII/punycode host, shortener, or '@' in the URL."""
    if not urls:
        return 0.0
    for url in urls:
        full = url if "://" in url else "http://" + url
        host = (urlsplit(full).hostname or "").lower()
        if (_tld(host) in SUSPICIOUS_TLDS or _is_ip(host) or not host.isascii()
                or "xn--" in host or host in URL_SHORTENERS or "@" in url.split("://", 1)[-1]):
            return 1.0
    return 0.5


# ---------------------------------------------------------------- sentiment

@lru_cache(maxsize=None)
def _polarity(text: str) -> float:
    from textblob import TextBlob
    return float(TextBlob(text).sentiment.polarity)


def sentiment(text: str, language: str) -> float:
    """TextBlob polarity in [-1, 1]. TextBlob's lexicon is English-only, so Hindi text
    is scored as neutral (0); urgency features carry the Hindi persuasion signal.
    Cached, because cross-validation re-extracts features for every fold."""
    if language != "en" or not text.strip():
        return 0.0
    return _polarity(text)


def urgency_score(text: str, tokens: list[str], language: str) -> float:
    """Distinct urgency cues plus up to one point for exclamation marks."""
    return count_terms(tokens, URGENCY_TERMS[language]) + 0.5 * min(text.count("!"), 2)


# ---------------------------------------------------------------- keyword mining

class KeywordMiner:
    """Finds words that are much more common in phishing than legitimate emails of the
    same language (smoothed log-odds of document frequency), after stop-word removal."""

    def __init__(self, top_n: int = 50, min_doc_fraction: float = 0.002, min_docs: int = 10):
        self.top_n = top_n
        self.min_doc_fraction = min_doc_fraction
        self.min_docs = min_docs
        self.keywords_: dict[str, list[str]] = {}
        self.scores_: dict[str, list[tuple[str, float]]] = {}

    def fit(self, token_lists: list[list[str]], labels: np.ndarray, language: str) -> "KeywordMiner":
        labels = np.asarray(labels)
        n_pos, n_neg = int((labels == 1).sum()), int((labels == 0).sum())
        pos, neg = Counter(), Counter()
        for tokens, label in zip(token_lists, labels):
            (pos if label == 1 else neg).update(
                {t for t in tokens if len(t) > 1 and not t.isdigit()}
            )
        min_df = max(self.min_docs, int(self.min_doc_fraction * len(labels)))
        scored = []
        for token in pos:
            if pos[token] + neg[token] < min_df:
                continue
            log_odds = math.log((pos[token] + 1) / (n_pos + 2)) - math.log((neg[token] + 1) / (n_neg + 2))
            if log_odds > 0:
                scored.append((token, round(log_odds, 3)))
        scored.sort(key=lambda item: (-item[1], item[0]))
        self.scores_[language] = scored[: self.top_n]
        self.keywords_[language] = [token for token, _ in self.scores_[language]]
        return self


class FeatureExtractor:
    """fit() mines keywords per language from training rows; transform() builds the
    shared feature schema for any rows (training, test, or a single new email)."""

    def __init__(self, top_n_keywords: int = 50, domain_age: DomainAgeLookup | None = None):
        self.miner = KeywordMiner(top_n=top_n_keywords)
        self.domain_age = domain_age
        self.keywords_: dict[str, list[str]] = {}

    @property
    def feature_names(self) -> list[str]:
        return FEATURES + ([DOMAIN_AGE_FEATURE] if self.domain_age else [])

    def fit(self, df: pd.DataFrame) -> "FeatureExtractor":
        for language, part in df.groupby("language"):
            tokens = [
                tokenize(s, language) + tokenize(b, language)
                for s, b in zip(part["subject"], part["body"])
            ]
            self.miner.fit(tokens, part["label"].to_numpy(), language)
            mined = self.miner.keywords_[language]
            self.keywords_[language] = list(dict.fromkeys(SEED_KEYWORDS[language] + mined))
        return self

    def keyword_list(self, language: str) -> list[str]:
        return self.keywords_.get(language, SEED_KEYWORDS[language])

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for record in df.to_dict("records"):
            rows.append(self._row(record))
        return pd.DataFrame(rows, columns=self.feature_names, index=df.index).astype(float)

    def _row(self, r: dict) -> dict:
        language = r["language"]
        subject, body = str(r.get("subject") or ""), str(r.get("body") or "")
        urls_field = str(r.get("urls") or "")
        domain = extract_domain(r.get("sender") or "")
        keywords = self.keyword_list(language)
        subject_tokens = tokenize(subject, language, remove_stop_words=False)
        body_tokens = tokenize(body, language, remove_stop_words=False)
        kw_subject = count_terms(subject_tokens, keywords)
        kw_body = count_terms(body_tokens, keywords)
        urls = extract_urls(urls_field, body)
        time_susp, weekend = time_features(r.get("date"))
        row = {
            "domain_suspicion": domain_suspicion(domain),
            "sender_reputation": sender_reputation(domain),
            "time_suspicion": time_susp,
            "is_weekend": weekend,
            "keyword_suspicion": float(kw_subject + kw_body > 0),
            "keyword_count_subject": kw_subject,
            "keyword_count_body": kw_body,
            "subject_urgency": urgency_score(subject, subject_tokens, language),
            "body_urgency": urgency_score(body, body_tokens, language),
            "subject_length": len(subject),
            "body_length": len(body),
            "subject_hyperlink_count": count_hyperlinks(subject),
            "body_hyperlink_count": count_hyperlinks(body),
            "url_count": len(urls),
            "url_suspicion": url_suspicion(urls),
            "subject_sentiment": sentiment(subject, language),
            "body_sentiment": sentiment(body, language),
            "is_hindi": float(language == "hi"),
        }
        if self.domain_age:
            row[DOMAIN_AGE_FEATURE] = DomainAgeLookup.suspicion(self.domain_age.age_months(domain))
        return row

