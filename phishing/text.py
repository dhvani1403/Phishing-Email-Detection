"""Text normalisation, tokenisation and lexicons (paper Section III-B and III-C).

Hindi needs care: Devanagari vowel signs and the virama are combining marks, which
Python's ``\\w`` does not match, so a plain ``re.findall(r"\\w+")`` splits Hindi words
apart. The token pattern below keeps whole Devanagari words together.
"""

from __future__ import annotations

import re
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ZERO_WIDTH_RE = re.compile("[​‌‍⁠﻿]")
URL_RE = re.compile(r"(?:https?://|www\.)[^\s'\"<>()\[\]{}]+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\S+@\S+")
# Letters/digits in any script, plus the Devanagari block (U+0900-U+097F) without
# the danda (U+0964) and double danda (U+0965), which are punctuation.
TOKEN_RE = re.compile(r"(?:[^\W_]|[ऀ-ॣ०-ॿ])+")
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
LATIN_RE = re.compile(r"[A-Za-z]")

HINDI_STOP_WORDS = frozenset(
    """
    के का की को में है हैं और से पर यह वह एक था थी थे हो भी तो ही कि जो कर किया करें करने
    करना लिए ने इस उस आप आपका आपके आपकी हम मैं हमारे हमारी हमारा कोई कुछ या तक साथ अपने
    अपना अपनी गया गई रहा रही रहे होगा होगी होंगे जा जाए जाएगा जाएगी सकते सकता सकती नहीं न
    इसे उसे उन उनके उनकी वे ये यहाँ यहां वहाँ वहां अब जब तब क्या कैसे क्यों द्वारा बाद पहले सभी
    हुआ हुई हुए होने होता होती होते रूप वाले वाली वाला दिया दी दे देने लिया ले लेने एवं तथा
    """.split()
)
STOP_WORDS = {"en": frozenset(ENGLISH_STOP_WORDS), "hi": HINDI_STOP_WORDS}
# The scripts do not overlap, so one combined list works for mixed Hindi/English corpora.
STOP_WORDS["all"] = STOP_WORDS["en"] | STOP_WORDS["hi"]

# Seed phishing keywords. The paper names "win", "verify", "account", "reward", "click"
# and the Hindi counterparts इनाम, पासवर्ड, सत्यापित करें. These seeds are combined with
# keywords mined from the training data (see features.KeywordMiner).
SEED_KEYWORDS = {
    "en": [
        "win", "winner", "won", "prize", "reward", "lottery", "free", "offer", "bonus",
        "claim", "verify", "verification", "account", "password", "login", "click",
        "update", "bank", "otp", "suspend", "confirm", "cash", "gift", "click here",
    ],
    "hi": [
        "इनाम", "पासवर्ड", "सत्यापित", "सत्यापित करें", "क्लिक", "यहाँ क्लिक करें", "खाता",
        "खाते", "लॉगिन", "बैंक", "फ्री", "मुफ्त", "ऑफ़र", "ऑफर", "जीत", "जीतें", "लॉटरी",
        "पुरस्कार", "ओटीपी", "भुगतान", "रिचार्ज", "अपडेट", "डाउनलोड", "केवाईसी", "लोन",
        "निवेश", "कैशबैक", "उपहार",
    ],
}

# Urgency cues used for the "subject urgency score" the paper discusses in Section IV-C.
URGENCY_TERMS = {
    "en": [
        "urgent", "urgently", "immediately", "immediate", "now", "today", "asap", "expire",
        "expires", "expired", "expiring", "suspend", "suspended", "deadline", "final notice",
        "last chance", "limited time", "act now", "within 24 hours", "alert", "warning",
        "action required", "attention", "important",
    ],
    "hi": [
        "तुरंत", "तत्काल", "अभी", "जल्दी", "आज ही", "समाप्त", "निलंबित", "बंद", "24 घंटे",
        "अंतिम", "चेतावनी", "ज़रूरी", "जरूरी", "अत्यावश्यक", "सीमित समय", "आखिरी", "सावधान",
    ],
}


def normalize_text(text: object) -> str:
    """Unicode-normalise (NFC), drop zero-width characters, lowercase, and mask URLs
    and email addresses so they do not become vocabulary."""
    if text is None or (isinstance(text, float) and text != text):
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = ZERO_WIDTH_RE.sub("", text)
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    return text


def tokenize(text: object, language: str, remove_stop_words: bool = True) -> list[str]:
    """Normalise, strip punctuation/special symbols, and (optionally) drop stop words."""
    tokens = TOKEN_RE.findall(normalize_text(text))
    if remove_stop_words:
        stops = STOP_WORDS.get(language, frozenset())
        tokens = [t for t in tokens if t not in stops]
    return tokens


def count_terms(tokens: list[str], terms: list[str]) -> int:
    """Count how many distinct terms occur. Single words match whole tokens; phrases
    match as consecutive tokens. Matching is done on normalised tokens, stop words kept."""
    token_set = set(tokens)
    joined = " " + " ".join(tokens) + " "
    hits = 0
    for term in terms:
        term_tokens = TOKEN_RE.findall(normalize_text(term))
        if not term_tokens:
            continue
        if len(term_tokens) == 1:
            hits += term_tokens[0] in token_set
        else:
            hits += (" " + " ".join(term_tokens) + " ") in joined
    return hits


def detect_language(*texts: object) -> str:
    """'hi' when Devanagari characters outnumber Latin ones, else 'en'."""
    joined = " ".join(str(t) for t in texts if t is not None)
    return "hi" if len(DEVANAGARI_RE.findall(joined)) > len(LATIN_RE.findall(joined)) else "en"
