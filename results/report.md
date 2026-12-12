# Results: paper-aligned pipeline

Generated 2026-12-12 17:36 by `run_pipeline.py` (seed 42, test share 0.2, 15 tuning configurations, WHOIS domain age off). Python 3.10.20.

Each section mirrors a part of the paper. Numbers come from a held-out test split that was made before any resampling, with identical email bodies kept on one side of the split.

## Data (paper §III-A)

| Dataset | Status | Rows used | Label counts (0 / 1) | Exact duplicates removed | Missing bodies |
|---|---|---|---|---|---|
| English | missing: Cleaned_English_Dataset.xlsx | – | – | – | – |
| Hindi | loaded | 20000 | 10000 / 10000 | 0 | 0 |
| English, second dataset (body text only) | loaded | 17535 | 10979 / 6556 | 563 | 0 |

The second English dataset is not part of the paper; it is used only to test generalisation. It has no sender, date, subject or URL fields.

Label 1 = phishing/spam, 0 = legitimate/ham. The Hindi data is labelled spam/ham, so its '1' means spam.

## Hindi

Train 16500 rows {'0': 7956, '1': 8544}, test 3500 rows {'0': 2044, '1': 1456}, 8471 distinct body groups.

### Classification report on the held-out test split (compare with paper Table V)

| Metric | Phishing (1) | Legitimate (0) |
|---|---|---|
| Precision | 1.0000 | 1.0000 |
| Recall | 1.0000 | 1.0000 |
| F1-score | 1.0000 | 1.0000 |
| Support | 1456 | 2044 |

Accuracy **1.0000** · macro F1 1.0000 · ROC-AUC 1.0000 · confusion matrix [[TN, FP], [FN, TP]] = [[2044, 0], [0, 1456]]

Tuned hyperparameters (grouped 3-fold CV macro F1 1.0): `{"subsample": 0.8, "scale_pos_weight": 1.0, "n_estimators": 400, "min_child_weight": 5, "max_depth": 8, "learning_rate": 0.1, "colsample_bytree": 1.0}`

### Comparison with conventional models (paper abstract and §II)

Same features, same split, SMOTE on training rows only.

| Model | Accuracy | Macro F1 | Phishing recall | Legitimate recall | ROC-AUC |
|---|---|---|---|---|---|
| XGBoost (tuned) — proposed | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Logistic regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Linear SVM | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| XGBoost (default parameters) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| TF-IDF + logistic regression (text only) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### 5-fold grouped cross-validation (mean ± standard deviation)

Every fold: keywords mined and XGBoost tuned (8 configurations, inner grouped CV) on the training folds only; scored on the held-out fold.

| Model | Accuracy | Macro F1 | Phishing recall | Legitimate recall | ROC-AUC |
|---|---|---|---|---|---|
| XGBoost (tuned) — proposed | 0.9354 ± 0.1445 | 0.9340 ± 0.1475 | 0.8905 ± 0.2449 | 1.0000 ± 0.0000 | 0.9452 ± 0.1224 |
| Logistic regression | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Random Forest | 0.9354 ± 0.1445 | 0.9340 ± 0.1475 | 0.8905 ± 0.2449 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Linear SVM | 0.9354 ± 0.1445 | 0.9340 ± 0.1475 | 0.8905 ± 0.2449 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| XGBoost (default parameters) | 0.9354 ± 0.1445 | 0.9340 ± 0.1475 | 0.8905 ± 0.2449 | 1.0000 ± 0.0000 | 0.9452 ± 0.1224 |
| TF-IDF + logistic regression (text only) | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

### Which kinds of evidence carry the signal (feature-group ablation)

Default XGBoost trained on one feature group only, and on every feature except that group.

| Feature group | Only this group: accuracy / macro F1 | Without this group: accuracy / macro F1 |
|---|---|---|
| Keywords and urgency | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| Structure and URLs | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| Sender domain | 0.4466 / 0.4086 | 1.0000 / 1.0000 |
| Sending time | 0.4571 / 0.4482 | 1.0000 / 1.0000 |
| Sentiment | 0.5840 / 0.3687 | 1.0000 / 1.0000 |

### The paper's original evaluation protocol, for comparison

SMOTE on all rows (+0 synthetic), then a random 70/30 split, default XGBoost: accuracy **1.0000**, macro F1 1.0000, test support 3000 / 3000. This protocol lets synthetic copies of training emails and duplicate bodies into the test set, so it overstates performance. It is reported only to compare with the paper's Table V.

### SHAP feature contributions on the test split (paper §IV-C)

| Rank | Feature | Mean \|SHAP\| | Mean SHAP (+ pushes towards phishing) |
|---|---|---|---|
| 1 | keyword_count_subject | 7.2332 | -1.2128 |
| 2 | domain_suspicion | 0.0000 | +0.0000 |
| 3 | body_length | 0.0000 | +0.0000 |
| 4 | body_sentiment | 0.0000 | +0.0000 |
| 5 | subject_sentiment | 0.0000 | +0.0000 |
| 6 | url_suspicion | 0.0000 | +0.0000 |
| 7 | url_count | 0.0000 | +0.0000 |
| 8 | body_hyperlink_count | 0.0000 | +0.0000 |
| 9 | subject_hyperlink_count | 0.0000 | +0.0000 |
| 10 | subject_length | 0.0000 | +0.0000 |
| 11 | sender_reputation | 0.0000 | +0.0000 |
| 12 | body_urgency | 0.0000 | +0.0000 |
| 13 | subject_urgency | 0.0000 | +0.0000 |
| 14 | keyword_count_body | 0.0000 | +0.0000 |
| 15 | keyword_suspicion | 0.0000 | +0.0000 |
| 16 | is_weekend | 0.0000 | +0.0000 |
| 17 | time_suspicion | 0.0000 | +0.0000 |
| 18 | is_hindi | 0.0000 | +0.0000 |

![hi_shap_beeswarm.png](hi_shap_beeswarm.png) ![hi_shap_bar.png](hi_shap_bar.png)

### Suspicion levels from the cumulative SHAP score (paper §III-F)

Score = sum of an email's SHAP values (base value -0.0021). Levels: > 2.0 highly, > 0.0 medium, otherwise less suspicious.

| Level | Legitimate test emails | Phishing test emails |
|---|---|---|
| less suspicious | 2044 | 0 |
| medium suspicious | 0 | 0 |
| highly suspicious | 0 | 1456 |

Top mined keywords (smoothed log-odds, training split only): Hindi: यूज़र, क्लिक, अभी, तुरंत, निवेश, इनाम, खाता, निलंबित, बैंक, जीत, पाने, लॉटरी, लोन, स्वीकृत, पाएं

## English, second dataset (body text only)

Train 14150 rows {'0': 8894, '1': 5256}, test 3385 rows {'0': 2085, '1': 1300}, 17191 distinct body groups.

### Classification report on the held-out test split (compare with paper Table V)

| Metric | Phishing (1) | Legitimate (0) |
|---|---|---|
| Precision | 0.7896 | 0.8208 |
| Recall | 0.6900 | 0.8854 |
| F1-score | 0.7365 | 0.8519 |
| Support | 1300 | 2085 |

Accuracy **0.8103** · macro F1 0.7942 · ROC-AUC 0.8785 · confusion matrix [[TN, FP], [FN, TP]] = [[1846, 239], [403, 897]]

Tuned hyperparameters (grouped 3-fold CV macro F1 0.8146): `{"subsample": 1.0, "scale_pos_weight": 0.8, "n_estimators": 400, "min_child_weight": 1, "max_depth": 3, "learning_rate": 0.1, "colsample_bytree": 0.8}`

### Comparison with conventional models (paper abstract and §II)

Same features, same split, SMOTE on training rows only.

| Model | Accuracy | Macro F1 | Phishing recall | Legitimate recall | ROC-AUC |
|---|---|---|---|---|---|
| XGBoost (tuned) — proposed | 0.8103 | 0.7942 | 0.6900 | 0.8854 | 0.8785 |
| Logistic regression | 0.7713 | 0.7586 | 0.7046 | 0.8129 | 0.8381 |
| Random Forest | 0.8083 | 0.7963 | 0.7369 | 0.8528 | 0.8739 |
| Linear SVM | 0.7666 | 0.7533 | 0.6954 | 0.8110 | 0.8321 |
| XGBoost (default parameters) | 0.8130 | 0.7992 | 0.7177 | 0.8724 | 0.8805 |
| TF-IDF + logistic regression (text only) | 0.9846 | 0.9838 | 0.9846 | 0.9847 | 0.9982 |

### 5-fold grouped cross-validation (mean ± standard deviation)

Every fold: keywords mined and XGBoost tuned (8 configurations, inner grouped CV) on the training folds only; scored on the held-out fold.

| Model | Accuracy | Macro F1 | Phishing recall | Legitimate recall | ROC-AUC |
|---|---|---|---|---|---|
| XGBoost (tuned) — proposed | 0.8258 ± 0.0123 | 0.8090 ± 0.0120 | 0.7095 ± 0.0421 | 0.8954 ± 0.0271 | 0.8925 ± 0.0087 |
| Logistic regression | 0.7909 ± 0.0141 | 0.7763 ± 0.0129 | 0.7157 ± 0.0146 | 0.8358 ± 0.0147 | 0.8522 ± 0.0090 |
| Random Forest | 0.8155 ± 0.0055 | 0.8022 ± 0.0058 | 0.7439 ± 0.0086 | 0.8583 ± 0.0056 | 0.8833 ± 0.0085 |
| Linear SVM | 0.7843 ± 0.0124 | 0.7691 ± 0.0107 | 0.7048 ± 0.0117 | 0.8319 ± 0.0141 | 0.8469 ± 0.0095 |
| XGBoost (default parameters) | 0.8268 ± 0.0091 | 0.8123 ± 0.0082 | 0.7334 ± 0.0121 | 0.8826 ± 0.0097 | 0.8922 ± 0.0083 |
| TF-IDF + logistic regression (text only) | 0.9857 ± 0.0029 | 0.9847 ± 0.0033 | 0.9849 ± 0.0027 | 0.9862 ± 0.0042 | 0.9984 ± 0.0002 |

### Which kinds of evidence carry the signal (feature-group ablation)

Default XGBoost trained on one feature group only, and on every feature except that group.

| Feature group | Only this group: accuracy / macro F1 | Without this group: accuracy / macro F1 |
|---|---|---|
| Keywords and urgency | 0.7285 / 0.7098 | 0.6789 / 0.6711 |
| Structure and URLs | 0.6109 / 0.6064 | 0.7433 / 0.7278 |
| Sender domain | 0.6160 / 0.3812 | 0.8130 / 0.7992 |
| Sending time | 0.6160 / 0.3812 | 0.8130 / 0.7992 |
| Sentiment | 0.6077 / 0.5938 | 0.8021 / 0.7862 |

### The paper's original evaluation protocol, for comparison

SMOTE on all rows (+4423 synthetic), then a random 70/30 split, default XGBoost: accuracy **0.8481**, macro F1 0.8480, test support 3294 / 3294. This protocol lets synthetic copies of training emails and duplicate bodies into the test set, so it overstates performance. It is reported only to compare with the paper's Table V.

### SHAP feature contributions on the test split (paper §IV-C)

| Rank | Feature | Mean \|SHAP\| | Mean SHAP (+ pushes towards phishing) |
|---|---|---|---|
| 1 | keyword_count_body | 0.8939 | -0.0258 |
| 2 | body_length | 0.8469 | -0.0984 |
| 3 | body_urgency | 0.6135 | -0.1479 |
| 4 | url_suspicion | 0.5962 | -0.2130 |
| 5 | keyword_suspicion | 0.5709 | -0.0810 |
| 6 | body_sentiment | 0.3455 | +0.0319 |
| 7 | url_count | 0.1097 | -0.0220 |
| 8 | body_hyperlink_count | 0.1057 | +0.0431 |
| 9 | domain_suspicion | 0.0000 | +0.0000 |
| 10 | subject_hyperlink_count | 0.0000 | +0.0000 |
| 11 | subject_sentiment | 0.0000 | +0.0000 |
| 12 | subject_length | 0.0000 | +0.0000 |
| 13 | sender_reputation | 0.0000 | +0.0000 |
| 14 | subject_urgency | 0.0000 | +0.0000 |
| 15 | keyword_count_subject | 0.0000 | +0.0000 |
| 16 | is_weekend | 0.0000 | +0.0000 |
| 17 | time_suspicion | 0.0000 | +0.0000 |
| 18 | is_hindi | 0.0000 | +0.0000 |

![ext_shap_beeswarm.png](ext_shap_beeswarm.png) ![ext_shap_bar.png](ext_shap_bar.png)

### Suspicion levels from the cumulative SHAP score (paper §III-F)

Score = sum of an email's SHAP values (base value -0.2211). Levels: > 2.0 highly, > 0.0 medium, otherwise less suspicious.

| Level | Legitimate test emails | Phishing test emails |
|---|---|---|
| less suspicious | 1801 | 359 |
| medium suspicious | 248 | 434 |
| highly suspicious | 36 | 507 |

Top mined keywords (smoothed log-odds, training split only): English: meds, cialis, medications, wiil, paliourg, ail, pharmacy, xanax, piease, andmanyother, oniine, oniy, shouid, rolex, ooking

## Sample emails (paper Tables I–IV)

The four emails from the paper's Table I, scored by each trained model.

| Email | Model | Prediction | Probability | SHAP score | Level | Top contributors |
|---|---|---|---|---|---|---|
| Hindi phishing | Hindi | 1 | 0.9993 | +7.24 | highly suspicious | keyword_count_subject (+7.24), domain_suspicion (+0.00), body_length (+0.00) |
| Hindi legitimate | Hindi | 0 | 0.0007 | -7.23 | less suspicious | keyword_count_subject (-7.23), domain_suspicion (+0.00), body_length (+0.00) |
| English phishing | Hindi | 1 | 0.9993 | +7.24 | highly suspicious | keyword_count_subject (+7.24), domain_suspicion (+0.00), body_length (+0.00) |
| English legitimate | Hindi | 0 | 0.0007 | -7.23 | less suspicious | keyword_count_subject (-7.23), domain_suspicion (+0.00), body_length (+0.00) |

Feature values (paper Tables III–IV) are in `sample_predictions.csv`.
