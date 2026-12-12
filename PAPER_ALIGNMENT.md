# How the code follows the paper

Paper: *Multilingual Phishing Analysis: Feature-Based Scoring and Level Classification*.

`run_pipeline.py` and the `phishing/` package implement the methodology in Section III. The original notebook (`notebooks/phishing-email-detection.ipynb`) is kept unchanged as the exploratory record. The table below maps each part of the paper to the code, and notes where the code deliberately differs from what the paper reports.

## Methodology, section by section

| Paper | What it says | Where it is implemented |
|---|---|---|
| §III-A Data input | Concatenate Hindi and English datasets into one schema: sender, receiver, date, subject, body, URLs, label | `phishing/data.py`: `load_datasets`, `standardize` (spam/ham → 1/0, exact duplicates removed) |
| §III-B Preprocessing | Lowercase; remove stop words, special symbols and punctuation; Unicode-normalise Hindi | `phishing/text.py`: `normalize_text` (NFC, zero-width removal, lowercase), `tokenize` (keeps Devanagari vowel signs, drops danda and punctuation, English and Hindi stop-word lists) |
| §III-B | Parse timestamps for off-hours and weekend sending; extract sender domains | `features.time_features`, `features.extract_domain` |
| §III-C Domain features | Flag dubious TLDs such as .ru, .cn, .win; recently registered domains | `domain_suspicion` (TLD list includes .win and .gift, plus IP and internationalised domains); `DomainAgeLookup` with `--whois` |
| §III-C Keywords | Phishing trigger words in English and Hindi, "dynamically scouted" from both corpora | Seed lists in `text.SEED_KEYWORDS` plus `KeywordMiner`, which mines words far more common in phishing than legitimate emails, from the **training split only** |
| §III-C Structure and time | Subject length, hyperlink count, time-of-day markers | `subject_length`, `body_length`, `*_hyperlink_count`, `url_count`, `url_suspicion`, `time_suspicion`, `is_weekend` |
| §III-C Sentiment and urgency | TextBlob polarity and urgency | `sentiment` (TextBlob, English); `urgency_score` (urgency lexicon in both languages) |
| §III-C Sender reputation | Score quantifying domain trust | `sender_reputation` (0 trusted … 1 suspicious, with lexical red flags) |
| §III-D SMOTE | Oversample the minority class | `modeling.smote_pipeline`: SMOTE inside an imblearn Pipeline, so it only ever sees training rows |
| §III-E XGBoost | Separate Hindi and English models, then a multilingual model; tune learning rate, depth and class weight | `run_experiment` for `hi`, `en`, `multi`; `modeling.tune_xgboost` (randomised search with grouped CV) |
| §II / abstract | Better than conventional ML | `modeling.baseline_models`: logistic regression, Random Forest, linear SVM, default XGBoost on the same split |
| §III-F SHAP | Per-feature contributions summed into a cumulative suspicion score with three levels | `explain.suspicion_table`: score = sum of SHAP values; > 2 highly, > 0 medium, else less suspicious |
| §III-G Output | Label, probability, suspicion level, contributing features | `predict.predict_email` |
| §IV-A–C Tables I–IV | Four sample emails with features, predictions and levels | `predict.PAPER_SAMPLE_EMAILS`, written to `results/sample_predictions.csv` |
| §IV-C SHAP analysis | Which features drive decisions | Global mean \|SHAP\| tables and plots, plus the feature-group ablation in `results/report.md` |
| §IV-D Table V | Classification report | Same layout in `results/report.md`, from a held-out test split |

## Where the code deliberately differs from what the paper reports

1. **Evaluation.** The paper's 96% came from SMOTE applied to the whole English dataset before a random 70/30 split. That puts synthetic copies of training emails, and repeated bodies, into the test set. The Table V supports (6549 / 6548) match that procedure exactly. Here the test split is made first, grouped by email body, and SMOTE runs on training data only. The old procedure is still run and reported next to the new one (`modeling.paper_protocol`) so the difference is visible.
2. **Direction of SMOTE.** The paper says legitimate emails outnumber phishing ones. In the English data, label 1 is the majority (21,827 vs 16,841), so SMOTE creates synthetic *legitimate* emails. The Hindi data is already balanced, so SMOTE adds nothing.
3. **Hindi sentiment.** TextBlob only covers English. Hindi emails get a neutral 0. The urgency lexicon covers both languages.
4. **Domain age.** This needs live WHOIS lookups, so it is optional (`--whois`) and cached. The final notebook used a placeholder in its place.
5. **Suspicion score.** The sum of SHAP values equals the model's log-odds output minus a constant. The three levels are bands of model confidence with a per-feature breakdown, not a separate signal. The thresholds (0 and 2) come from the original notebook; the paper does not state them.

## Current results and what they mean

Full tables: `results/report.md`. The paper's English dataset (`Cleaned_English_Dataset.xlsx`) was not available for this run, so there is no number directly comparable with Table V yet. Two datasets were run.

### Hindi (the paper's dataset)

The data is template-generated:
- every email carries the same send time;
- its 10 URLs and 6 sender domains are spread evenly across spam and ham.

Sender-domain and timing features therefore score at or below chance. Results in 5-fold grouped cross-validation:
- **Four of the five folds:** every model scores 100%.
- **The fifth fold:** that fold's test set held all 1,589 spam emails that have no link in the body. They come from a single template, so the duplicate-aware split kept them together. The tree models (XGBoost, Random Forest) and the linear SVM missed every one: they had learned "link in body = spam". Logistic regression on the same features and the TF-IDF text model still scored 100%.
- **Mean for the proposed model:** 93.5% ± 14.5%.

The Hindi data can't show that one model beats another. It does show that the tree models learned a template shortcut.

### English, second dataset (not in the paper; body text only)

`Phishing_Email.csv`: 17,535 emails after removing empty texts and duplicates. It has no sender, date, subject or URL fields, so domain, timing and subject features can't be tested on it. Its "phishing" class looks like general spam: the top mined words are drug and replica-watch terms.

5-fold grouped cross-validation, nested tuning:

| Model | Accuracy | Macro F1 |
|---|---|---|
| XGBoost, tuned (proposed) | 82.6% ± 1.2 | 80.9% ± 1.2 |
| XGBoost, default parameters | 82.7% ± 0.9 | 81.2% ± 0.8 |
| Random Forest | 81.6% ± 0.6 | 80.2% ± 0.6 |
| Logistic regression | 79.1% ± 1.4 | 77.6% ± 1.3 |
| Linear SVM | 78.4% ± 1.2 | 76.9% ± 1.1 |
| **TF-IDF + logistic regression (plain text model)** | **98.6% ± 0.3** | **98.5% ± 0.3** |

- **Against other models on the same features:** XGBoost beats logistic regression and SVM by 3–4 points, but ties Random Forest. Tuning adds nothing over the default settings.
- **Against a plain text model:** the paper's hand-made features lose by about 16 points to a standard bag-of-words model.
- **The paper's original evaluation** gives 84.8% on the same data, about 2 points higher than the leak-free result. On data with more duplicates the gap would be larger.
- **SHAP:** the top features are body keyword count, body length, urgency and URL suspicion. This is consistent with §IV-C on the features that could be tested.
- **Suspicion levels:**
  - "highly suspicious" is 93% phishing (507 of 543);
  - "less suspicious" still contains 28% of all phishing emails (359 of 1,300).

## Paper statements the current evidence does not support

- 96% accuracy for the multilingual model: not yet measured with a sound split.
- Outperforming conventional ML: on the second English dataset it beats logistic regression and SVM but ties Random Forest, and loses to a plain TF-IDF text model by about 16 points. On Hindi everything ties.
- The SHAP ranking in §IV-C (keywords, then domain reputation, hyperlinks, subject urgency): keywords, urgency and URLs do matter on the second English dataset. Domain reputation adds nothing on Hindi and could not be tested in English yet.
- Table III values for domain age (2, 3) and time suspicion (0.5 for 10:00 and 11:30): no version of the code produces them.
- Table IV cross-model probabilities: identical values for different emails suggest they were copied, not computed.
