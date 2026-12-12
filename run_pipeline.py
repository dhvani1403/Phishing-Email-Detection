"""Run the paper's full pipeline and write results/report.md.

    python run_pipeline.py                      # datasets in ./data or $PROJECT_DATA_DIR
    python run_pipeline.py --data-dir /path     # datasets elsewhere
    python run_pipeline.py --whois              # add WHOIS domain age (network access)

Runs a Hindi model and an English model, then the merged multilingual model, for
whichever datasets are present. Only aggregate metrics and the paper's four synthetic
sample emails are written out; no email content from the datasets.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from phishing import explain, modeling
from phishing.data import duplicate_groups, load_datasets, load_external_text_dataset
from phishing.features import BODY_TEXT_FEATURES, DomainAgeLookup, FeatureExtractor
from phishing.predict import PAPER_SAMPLE_EMAILS, TrainedModel, predict_emails

LANGUAGE_NAMES = {"hi": "Hindi", "en": "English", "multi": "Multilingual (Hindi + English)",
                  "ext": "English, second dataset (body text only)"}
EXTERNAL_DEFAULT = "Phishing_Email.csv"


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def run_experiment(key: str, train: pd.DataFrame, test: pd.DataFrame, args, out_dir: Path,
                   domain_age: DomainAgeLookup | None) -> tuple[TrainedModel, dict]:
    name = LANGUAGE_NAMES[key]
    log(f"{name}: extracting features ({len(train)} train / {len(test)} test)")
    extractor = FeatureExtractor(top_n_keywords=args.keywords, domain_age=domain_age).fit(train)
    X_train, X_test = extractor.transform(train), extractor.transform(test)
    y_train, y_test = train["label"].to_numpy(), test["label"].to_numpy()

    log(f"{name}: tuning XGBoost ({args.n_iter} configurations, grouped 3-fold CV)")
    model, tuning = modeling.tune_xgboost(X_train, y_train, train["group"].to_numpy(),
                                          n_iter=args.n_iter, seed=args.seed)
    result = {
        "name": name,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_labels": {str(k): int(v) for k, v in train["label"].value_counts().sort_index().items()},
        "test_labels": {str(k): int(v) for k, v in test["label"].value_counts().sort_index().items()},
        "duplicate_groups": int(pd.concat([train, test])["group"].nunique()),
        "features": extractor.feature_names,
        "mined_keywords": {lang: extractor.miner.scores_.get(lang, [])[:20] for lang in sorted(train["language"].unique())},
        "tuning": tuning,
        "test": modeling.evaluate(model, X_test, y_test),
    }

    if key == "multi":
        result["test_by_language"] = {
            lang: modeling.evaluate(model, X_test[test["language"] == lang], y_test[(test["language"] == lang).to_numpy()])
            for lang in sorted(test["language"].unique())
        }

    if not args.skip_baselines:
        log(f"{name}: baselines")
        result["baselines"] = {}
        for label, baseline in modeling.baseline_models(args.seed).items():
            baseline.fit(X_train, y_train)
            result["baselines"][label] = modeling.evaluate(baseline, X_test, y_test)
        text_model = modeling.text_baseline(args.seed).fit(modeling.email_text(train), y_train)
        result["baselines"][modeling.TEXT_BASELINE_NAME] = modeling.evaluate(
            text_model, modeling.email_text(test), y_test)

    if not args.skip_cv:
        log(f"{name}: {args.cv_folds}-fold grouped cross-validation (nested tuning, {args.cv_n_iter} configurations)")
        result["cross_validation"] = modeling.cross_validate(
            pd.concat([train, test], ignore_index=True),
            lambda: FeatureExtractor(top_n_keywords=args.keywords, domain_age=domain_age),
            n_splits=args.cv_folds, n_iter=args.cv_n_iter, seed=args.seed,
            include_baselines=not args.skip_baselines, log=log)

    log(f"{name}: feature-group ablation")
    result["ablation"] = modeling.ablation(X_train, y_train, X_test, y_test, seed=args.seed)

    log(f"{name}: re-running the paper's original evaluation protocol for comparison")
    everything = pd.concat([train, test])
    protocol_extractor = FeatureExtractor(top_n_keywords=args.keywords, domain_age=domain_age).fit(everything)
    result["paper_protocol"] = modeling.paper_protocol(
        protocol_extractor.transform(everything), everything["label"].to_numpy(), seed=args.seed)

    log(f"{name}: SHAP explanations")
    importance = explain.global_importance(model, X_test)
    result["shap_importance"] = [
        {"feature": f, "mean_abs_shap": round(float(r.mean_abs_shap), 4), "mean_shap": round(float(r.mean_shap), 4)}
        for f, r in importance.iterrows()
    ]
    levels = explain.suspicion_table(model, X_test)
    crosstab = pd.crosstab(levels["suspicion_level"], pd.Series(y_test, index=X_test.index, name="label"))
    crosstab = crosstab.reindex(index=explain.LEVELS, columns=[0, 1], fill_value=0)
    result["suspicion_levels"] = {lvl: {"legitimate": int(row[0]), "phishing": int(row[1])}
                                  for lvl, row in crosstab.iterrows()}
    result["shap_base_value"] = round(levels.attrs["base_value"], 4)
    result["figures"] = [Path(p).name for p in explain.save_shap_plots(model, X_test, str(out_dir / key), name)]

    return TrainedModel(name=name, extractor=extractor, model=model), result


# ------------------------------------------------------------------ report

def fmt(value) -> str:
    return "–" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)


def classification_table(metrics: dict) -> list[str]:
    rep = metrics["report"]
    lines = ["| Metric | Phishing (1) | Legitimate (0) |", "|---|---|---|"]
    for metric, label in [("precision", "Precision"), ("recall", "Recall"), ("f1-score", "F1-score"), ("support", "Support")]:
        p, l = rep["Phishing (1)"][metric], rep["Legitimate (0)"][metric]
        if metric == "support":
            p, l = int(p), int(l)
        lines.append(f"| {label} | {fmt(p)} | {fmt(l)} |")
    lines += ["", f"Accuracy **{metrics['accuracy']:.4f}** · macro F1 {metrics['f1_macro']:.4f} · "
                  f"ROC-AUC {fmt(metrics['roc_auc'])} · confusion matrix [[TN, FP], [FN, TP]] = {metrics['confusion_matrix']}"]
    return lines


def comparison_table(result: dict) -> list[str]:
    rows = [("XGBoost (tuned) — proposed", result["test"])]
    rows += list(result.get("baselines", {}).items())
    lines = ["| Model | Accuracy | Macro F1 | Phishing recall | Legitimate recall | ROC-AUC |", "|---|---|---|---|---|---|"]
    for label, m in rows:
        lines.append(f"| {label} | {m['accuracy']:.4f} | {m['f1_macro']:.4f} | "
                     f"{m['report']['Phishing (1)']['recall']:.4f} | {m['report']['Legitimate (0)']['recall']:.4f} | {fmt(m['roc_auc'])} |")
    return lines


def write_report(out_dir: Path, meta: dict, data_report: dict, results: dict, samples: pd.DataFrame,
                 cross: dict) -> Path:
    L = ["# Results: paper-aligned pipeline", "",
         f"Generated {meta['generated']} by `run_pipeline.py` (seed {meta['seed']}, test share {meta['test_size']}, "
         f"{meta['n_iter']} tuning configurations, WHOIS domain age {'on' if meta['whois'] else 'off'}). "
         f"Python {meta['python']}.", "",
         "Each section mirrors a part of the paper. Numbers come from a held-out test split that was made before "
         "any resampling, with identical email bodies kept on one side of the split.", "",
         "## Data (paper §III-A)", "",
         "| Dataset | Status | Rows used | Label counts (0 / 1) | Exact duplicates removed | Missing bodies |",
         "|---|---|---|---|---|---|"]
    for lang, info in data_report["languages"].items():
        if info["status"] != "loaded":
            L.append(f"| {LANGUAGE_NAMES[lang]} | {info['status']} | – | – | – | – |")
            continue
        counts = info["label_counts"]
        L.append(f"| {LANGUAGE_NAMES[lang]} | loaded | {info['rows']} | {counts.get('0', 0)} / {counts.get('1', 0)} | "
                 f"{info['exact_duplicates_removed']} | {info['missing_body']} |")
    L += ["", "The second English dataset is not part of the paper; it is used only to test generalisation. "
          "It has no sender, date, subject or URL fields.", "", "Label 1 = phishing/spam, 0 = legitimate/ham. The Hindi data is labelled spam/ham, so its '1' means spam.", ""]

    for key, res in results.items():
        L += [f"## {res['name']}", "",
              f"Train {res['train_rows']} rows {res['train_labels']}, test {res['test_rows']} rows {res['test_labels']}, "
              f"{res['duplicate_groups']} distinct body groups.", "",
              "### Classification report on the held-out test split (compare with paper Table V)", ""]
        L += classification_table(res["test"])
        L += ["", f"Tuned hyperparameters (grouped 3-fold CV macro F1 {res['tuning']['cv_f1_macro']}): "
                  f"`{json.dumps(res['tuning']['best_params'])}`", ""]
        if "test_by_language" in res:
            L += ["### Multilingual model, by language of the test email", "",
                  "| Test language | Rows | Accuracy | Macro F1 | ROC-AUC |", "|---|---|---|---|---|"]
            for lang, m in res["test_by_language"].items():
                L.append(f"| {LANGUAGE_NAMES[lang]} | {m['n_test']} | {m['accuracy']:.4f} | {m['f1_macro']:.4f} | {fmt(m['roc_auc'])} |")
            L.append("")
        if "baselines" in res:
            L += ["### Comparison with conventional models (paper abstract and §II)", "",
                  "Same features, same split, SMOTE on training rows only.", ""]
            L += comparison_table(res) + [""]
        if "cross_validation" in res:
            cv = res["cross_validation"]
            L += [f"### {cv['n_splits']}-fold grouped cross-validation (mean ± standard deviation)", "",
                  f"Every fold: keywords mined and XGBoost tuned ({cv['inner_tuning_configs']} configurations, inner grouped CV) "
                  "on the training folds only; scored on the held-out fold.", "",
                  "| Model | Accuracy | Macro F1 | Phishing recall | Legitimate recall | ROC-AUC |", "|---|---|---|---|---|---|"]
            for label, m in cv["models"].items():
                cells = [f"{m[k]['mean']:.4f} ± {m[k]['std']:.4f}" if m[k] else "–"
                         for k in ("accuracy", "f1_macro", "phishing_recall", "legitimate_recall", "roc_auc")]
                L.append(f"| {label} | " + " | ".join(cells) + " |")
            L.append("")
        L += ["### Which kinds of evidence carry the signal (feature-group ablation)", "",
              "Default XGBoost trained on one feature group only, and on every feature except that group.", "",
              "| Feature group | Only this group: accuracy / macro F1 | Without this group: accuracy / macro F1 |",
              "|---|---|---|"]
        for group, ab in res["ablation"].items():
            only, without = ab["only_this_group"], ab["all_except_this_group"]
            L.append(f"| {group} | {only['accuracy']:.4f} / {only['f1_macro']:.4f} | "
                     f"{without['accuracy']:.4f} / {without['f1_macro']:.4f} |")
        L.append("")
        pp = res["paper_protocol"]
        L += ["### The paper's original evaluation protocol, for comparison", "",
              f"SMOTE on all rows (+{pp['synthetic_rows_added']} synthetic), then a random 70/30 split, default XGBoost: "
              f"accuracy **{pp['accuracy']:.4f}**, macro F1 {pp['f1_macro']:.4f}, test support "
              f"{int(pp['report']['Phishing (1)']['support'])} / {int(pp['report']['Legitimate (0)']['support'])}. "
              "This protocol lets synthetic copies of training emails and duplicate bodies into the test set, "
              "so it overstates performance. It is reported only to compare with the paper's Table V.", "",
              "### SHAP feature contributions on the test split (paper §IV-C)", "",
              "| Rank | Feature | Mean \\|SHAP\\| | Mean SHAP (+ pushes towards phishing) |", "|---|---|---|---|"]
        for rank, row in enumerate(res["shap_importance"], 1):
            L.append(f"| {rank} | {row['feature']} | {row['mean_abs_shap']:.4f} | {row['mean_shap']:+.4f} |")
        L += ["", " ".join(f"![{f}]({f})" for f in res["figures"]), "",
              "### Suspicion levels from the cumulative SHAP score (paper §III-F)", "",
              f"Score = sum of an email's SHAP values (base value {res['shap_base_value']}). "
              f"Levels: > {explain.DEFAULT_THRESHOLDS[1]} highly, > {explain.DEFAULT_THRESHOLDS[0]} medium, otherwise less suspicious.", "",
              "| Level | Legitimate test emails | Phishing test emails |", "|---|---|---|"]
        for lvl, row in res["suspicion_levels"].items():
            L.append(f"| {lvl} | {row['legitimate']} | {row['phishing']} |")
        L += ["", "Top mined keywords (smoothed log-odds, training split only): " + "; ".join(
            f"{LANGUAGE_NAMES[lang]}: " + ", ".join(w for w, _ in kws[:15]) for lang, kws in res["mined_keywords"].items()), ""]

    if cross:
        L += ["## Cross-dataset test: train on one English dataset, test on the other", "",
              "Only features both datasets provide (body text): " + ", ".join(f"`{f}`" for f in next(iter(cross.values()))["features"]) + ".", "",
              "| Train → test | Model | Accuracy | Macro F1 | Phishing recall | Legitimate recall | ROC-AUC |",
              "|---|---|---|---|---|---|---|"]
        for direction, res in cross.items():
            for label in ("XGBoost on body-text features", modeling.TEXT_BASELINE_NAME):
                m = res[label]
                L.append(f"| {direction} | {label} | {m['accuracy']:.4f} | {m['f1_macro']:.4f} | "
                         f"{m['report']['Phishing (1)']['recall']:.4f} | {m['report']['Legitimate (0)']['recall']:.4f} | {fmt(m['roc_auc'])} |")
        L.append("")

    if not samples.empty:
        L += ["## Sample emails (paper Tables I–IV)", "",
              "The four emails from the paper's Table I, scored by each trained model.", "",
              "| Email | Model | Prediction | Probability | SHAP score | Level | Top contributors |",
              "|---|---|---|---|---|---|---|"]
        for _, r in samples.iterrows():
            L.append(f"| {r['email']} | {r['model']} | {int(r['prediction'])} | {r['probability']:.4f} | "
                     f"{r['suspicion_score']:+.2f} | {r['suspicion_level']} | {r['top_contributors']} |")
        L += ["", "Feature values (paper Tables III–IV) are in `sample_predictions.csv`.", ""]

    path = out_dir / "report.md"
    path.write_text("\n".join(L))
    return path


# ------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--n-iter", type=int, default=15, help="XGBoost tuning configurations")
    ap.add_argument("--keywords", type=int, default=50, help="mined keywords per language")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--whois", action="store_true", help="look up domain age with WHOIS (network)")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--external", default=None,
                    help=f"second dataset for the generalisation test (default: {EXTERNAL_DEFAULT} in the data directory)")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--cv-n-iter", type=int, default=8, help="tuning configurations inside each CV fold")
    ap.add_argument("--skip-cv", action="store_true")
    args = ap.parse_args()

    started = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, data_report = load_datasets(args.data_dir)
    for lang, info in data_report["languages"].items():
        log(f"{LANGUAGE_NAMES[lang]} dataset: {info['status']}")
    external_path = Path(args.external) if args.external else Path(data_report["data_dir"]) / EXTERNAL_DEFAULT
    if external_path.is_file():
        frames["ext"], info = load_external_text_dataset(external_path)
        info["status"] = "loaded"
        data_report["languages"]["ext"] = info
        log(f"{LANGUAGE_NAMES['ext']}: loaded {info['rows']} rows from {external_path.name}")
    elif args.external:
        raise SystemExit(f"--external file not found: {external_path}")
    if not frames:
        raise SystemExit(f"No datasets found in {data_report['data_dir']}. See DATA_SETUP.md.")

    domain_age = DomainAgeLookup(out_dir / "whois_cache.json") if args.whois else None
    splits = {}
    for lang, df in frames.items():
        df = df.copy()
        df["group"] = duplicate_groups(df).to_numpy()
        tr, te = modeling.grouped_split(df["label"].to_numpy(), df["group"].to_numpy(), args.test_size, args.seed)
        splits[lang] = (df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True))

    experiments = {lang: splits[lang] for lang in ("hi", "en") if lang in splits}
    if "hi" in splits and "en" in splits:
        experiments["multi"] = (pd.concat([splits["hi"][0], splits["en"][0]], ignore_index=True),
                                pd.concat([splits["hi"][1], splits["en"][1]], ignore_index=True))
    else:
        log("Multilingual model skipped: it needs both the Hindi and the English dataset.")
    if "ext" in splits:
        experiments["ext"] = splits["ext"]

    trained, results = {}, {}
    for key, (train, test) in experiments.items():
        trained[key], results[key] = run_experiment(key, train, test, args, out_dir, domain_age)
    if domain_age:
        domain_age.save()

    cross = {}
    if "en" in frames and "ext" in frames:
        make = lambda: FeatureExtractor(top_n_keywords=args.keywords)  # noqa: E731
        for a, b in (("en", "ext"), ("ext", "en")):
            log(f"Cross-dataset: {LANGUAGE_NAMES[a]} -> {LANGUAGE_NAMES[b]}")
            cross[f"{LANGUAGE_NAMES[a]} → {LANGUAGE_NAMES[b]}"] = modeling.cross_dataset(
                frames[a], frames[b], make, BODY_TEXT_FEATURES, seed=args.seed)
    elif "ext" in frames:
        log("Cross-dataset test skipped: it needs the paper's English dataset as well.")

    sample_rows = []
    for key, tm in trained.items():
        if key == "ext":
            continue  # body-text-only model; the paper's sample emails are for the paper's models
        preds = predict_emails(PAPER_SAMPLE_EMAILS, tm)
        preds.insert(0, "model", tm.name)
        preds.insert(0, "email", [e["type"] for e in PAPER_SAMPLE_EMAILS])
        sample_rows.append(preds)
    samples = pd.concat(sample_rows, ignore_index=True) if sample_rows else pd.DataFrame()
    samples.to_csv(out_dir / "sample_predictions.csv", index=False)

    meta = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "seed": args.seed, "test_size": args.test_size,
            "n_iter": args.n_iter, "whois": args.whois, "python": platform.python_version(),
            "runtime_seconds": round(time.time() - started, 1)}
    (out_dir / "metrics.json").write_text(json.dumps(
        {"meta": meta, "data": data_report, "results": results, "cross_dataset": cross}, indent=2, ensure_ascii=False, default=float))
    report = write_report(out_dir, meta, data_report, results, samples, cross)
    log(f"Done in {meta['runtime_seconds']}s. Report: {report}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
