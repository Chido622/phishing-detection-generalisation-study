#!/usr/bin/env python3
"""Cross-dataset evaluation of ML classifiers for phishing URL detection.

Both datasets are reduced to the same URL-only lexical features, computed
here from the raw URL string, so feature definitions are identical across
datasets. See README.md for usage and the paper for the protocol.

Positive class = phishing (1). Legitimate = 0.
"""
import argparse
import json
import math
import re
import zlib
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

KEYWORDS = ["login", "signin", "secure", "account", "update", "verify",
            "bank", "confirm", "paypal", "password"]

def calculate_ks_statistic(sample1, sample2):
    """Calculate the two-sample Kolmogorov-Smirnov statistic."""
    a = np.sort(np.asarray(sample1, dtype=float))
    b = np.sort(np.asarray(sample2, dtype=float))

    if len(a) == 0 or len(b) == 0:
        return np.nan

    combined = np.sort(np.concatenate((a, b)))

    cdf_a = np.searchsorted(a, combined, side="right") / len(a)
    cdf_b = np.searchsorted(b, combined, side="right") / len(b)

    return float(np.max(np.abs(cdf_a - cdf_b)))
# ----------------------------------------------------------------- loading

def load_phiusiil(path):
    """PhiUSIIL: 1 = legitimate, 0 = phishing."""
    df = pd.read_csv(path, usecols=["URL", "label"])

    df = df.dropna(subset=["URL", "label"]).copy()
    df["label"] = pd.to_numeric(df["label"], errors="raise")

    labels = set(df["label"].unique())
    if not labels or not labels.issubset({0, 1}):
        raise ValueError(
            f"PhiUSIIL labels must contain only 0 and 1; found {sorted(labels)}"
        )

    return pd.DataFrame({
        "url": df["URL"],
        "label": (df["label"] == 0).astype(int)
    })


def load_hannousse(path):
    """Hannousse: legitimate = 0, phishing = 1."""
    df = pd.read_csv(path, usecols=["url", "status"])

    df = df.dropna(subset=["url", "status"]).copy()
    df["status"] = df["status"].astype(str).str.strip().str.lower()

    allowed = {"legitimate", "phishing"}
    statuses = set(df["status"].unique())

    if not statuses or not statuses.issubset(allowed):
        raise ValueError(
            f"Hannousse statuses must be legitimate or phishing; "
            f"found {sorted(statuses)}"
        )

    return pd.DataFrame({
        "url": df["url"],
        "label": (df["status"] == "phishing").astype(int)
    })



def normalise(url):
    u = str(url).strip().lower()
    if "://" not in u:
        u = "http://" + u
    return u


def clean(df):
    df = df.dropna().copy()
    df["url"] = df["url"].map(normalise)
    before = len(df)
    df = df.drop_duplicates("url").reset_index(drop=True)
    return df, before - len(df)


# ---------------------------------------------------------------- features
def entropy(s):
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def url_features(url):
    p = urlparse(url)
    host = (p.hostname or "")
    path, query = p.path or "", p.query or ""
    n = max(len(url), 1)
    digits = sum(ch.isdigit() for ch in url)
    letters = sum(ch.isalpha() for ch in url)
    special = n - digits - letters
    host_digits = sum(ch.isdigit() for ch in host)
    parts = host.split(".")
    is_ip = bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host))
    return {
        "url_len": len(url), "host_len": len(host),
        "path_len": len(path), "query_len": len(query),
        "n_dots": url.count("."), "n_hyphens": url.count("-"),
        "n_underscores": url.count("_"), "n_slashes": url.count("/"),
        "n_qmarks": url.count("?"), "n_equals": url.count("="),
        "n_ampersands": url.count("&"), "n_at": url.count("@"),
        "n_percent": url.count("%"),
        "n_digits": digits, "n_letters": letters, "n_special": special,
        "digit_ratio": digits / n, "letter_ratio": letters / n,
        "special_ratio": special / n,
        "host_digit_ratio": host_digits / max(len(host), 1),
        "host_hyphens": host.count("-"),
        "n_subdomains": 0 if is_ip else max(len(parts) - 2, 0),
        "is_ip_host": int(is_ip), "is_https": int(p.scheme == "https"),
        "has_port": int(_safe_port(p)),
        "has_punycode": int("xn--" in host), "has_www": int(host.startswith("www.")),
        "tld_len": len(parts[-1]) if parts else 0,
        "path_depth": path.count("/"),
        "n_keywords": sum(url.count(k) for k in KEYWORDS),
        "url_entropy": entropy(url),
    }


def _safe_port(p):
    try:
        return p.port is not None
    except ValueError:
        return False


def featurise(df):
    feats = pd.DataFrame([url_features(u) for u in df["url"]])
    host = df["url"].map(lambda u: urlparse(u).hostname or "")
    return feats, host


# ------------------------------------------------------------------ models
def make_model(name, seed):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)
    if name == "hgb":
        return HistGradientBoostingClassifier(random_state=seed)
    raise ValueError(name)


# ----------------------------------------------------------------- metrics
def evaluate(y, score, prefix=""):
    pred = (score >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    # ROC AUC is undefined when the evaluated partition contains only one class.
    # Keep the row and report NaN rather than crashing the entire experiment.
    auc = roc_auc_score(y, score) if len(np.unique(y)) == 2 else float("nan")
    prec, rec, _ = precision_recall_curve(y, score)
    f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "fpr": fp / max(fp + tn, 1), "fnr": fn / max(fn + tp, 1),
        "auc": auc,
        "brier": brier_score_loss(y, score),
        # diagnostic only: best F1 over thresholds chosen ON the test labels
        "f1_oracle_threshold": float(np.max(f1s)),
        "phishing_share": float(np.mean(y)),
    }


def tagged_rng(seed, *tag):
    """Deterministic RNG per (seed, tag) so every model sees identical folds/subsamples."""
    return np.random.default_rng([seed, zlib.crc32("|".join(tag).encode())])


def stratified_cap(X, y, cap, rng):
    if cap is None or len(y) <= cap:
        return np.arange(len(y))
    idx = []
    for cls in (0, 1):
        ci = np.where(y == cls)[0]
        k = int(round(cap * len(ci) / len(y)))
        idx.append(rng.choice(ci, size=min(k, len(ci)), replace=False))
    return np.concatenate(idx)


def group_folds(X, y, groups, k, seed):
    """Create hostname-separated folds while approximately preserving class balance."""
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    fold_of = np.full(len(y), -1, dtype=int)
    for fold_id, (_, test_idx) in enumerate(splitter.split(X, y, groups)):
        fold_of[test_idx] = fold_id
    if np.any(fold_of < 0):
        raise RuntimeError("Some rows were not assigned to a validation fold.")
    return fold_of


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phiusiil", required=True, help="PhiUSIIL_Phishing_URL_Dataset.csv")
    ap.add_argument("--hannousse", required=True, help="dataset_phishing.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--train-cap", type=int, default=50000)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--models", default="logreg,rf,hgb")
    a = ap.parse_args()
    if a.seeds < 1:
        ap.error("--seeds must be at least 1")
    if a.folds < 2:
        ap.error("--folds must be at least 2")
    if a.train_cap is not None and a.train_cap < 2:
        ap.error("--train-cap must be at least 2")
    requested_models = [m.strip() for m in a.models.split(",") if m.strip()]
    if not requested_models:
        ap.error("--models must contain at least one model")
    unknown_models = sorted(set(requested_models) - {"logreg", "rf", "hgb"})
    if unknown_models:
        ap.error(f"unknown model(s): {', '.join(unknown_models)}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    raw = {"PhiUSIIL": load_phiusiil(a.phiusiil),
           "Hannousse": load_hannousse(a.hannousse)}
    data, report = {}, {}
    for name, df in raw.items():
        df, dups = clean(df)
        X, host = featurise(df)
        y = df["label"].values
        if len(df) == 0 or len(np.unique(y)) != 2:
            raise ValueError(
                f"{name} must contain both classes (legitimate=0 and phishing=1) "
                f"after cleaning; found labels {np.unique(y).tolist()}."
            )
        if host.nunique() < a.folds:
            raise ValueError(
                f"{name} has only {host.nunique()} unique hostnames, fewer than "
                f"--folds={a.folds}. Reduce --folds or use a dataset with more hostnames."
            )
        data[name] = (X, y, host.values, df["url"].values)
        report[name] = {"rows_after_dedup": len(df), "duplicates_removed": dups,
                        "unique_hostnames": int(host.nunique()),
                        "phishing_share": float(y.mean())}
    names = list(data)
    overlap = set(data[names[0]][3]) & set(data[names[1]][3])
    report["exact_url_overlap_between_datasets"] = len(overlap)
    report["hostname_overlap_between_datasets"] = len(
        set(data[names[0]][2]) & set(data[names[1]][2]))
    (out / "dataset_report.json").write_text(json.dumps(report, indent=2))

    rows = []
    models = requested_models
    for seed in range(a.seeds):
        for m in models:
            # within-dataset: grouped k-fold by hostname
            for name in names:
                X, y, host, _ = data[name]
                fold = group_folds(
                    X, y, host, a.folds,
                    seed=int(zlib.crc32(f"{seed}|{name}".encode()) & 0x7FFFFFFF)
                )
                for f in range(a.folds):
                    tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
                    if len(te) == 0 or len(np.unique(y[te])) != 2:
                        raise ValueError(
                            f"{name} fold {f} does not contain both classes. "
                            "The hostname groups are too imbalanced for this fold count; "
                            "try fewer folds or inspect the dataset's class distribution by hostname."
                        )
                    tr = tr[stratified_cap(X.iloc[tr], y[tr], a.train_cap,
                                           tagged_rng(seed, 'within', name, str(f)))]
                    if len(tr) == 0 or len(np.unique(y[tr])) != 2:
                        raise ValueError(
                            f"{name} fold {f} training split does not contain both classes. "
                            "Increase --train-cap or inspect the dataset's class distribution."
                        )
                    clf = make_model(m, seed).fit(X.iloc[tr], y[tr])
                    s = clf.predict_proba(X.iloc[te])[:, 1]
                    rows.append({"protocol": "within", "train": name, "test": name,
                                 "model": m, "seed": seed, "fold": f,
                                 **evaluate(y[te], s)})
            # cross-dataset: train on all of A, test on all of B
            for src, dst in [(names[0], names[1]), (names[1], names[0])]:
                Xs, ys, _, _ = data[src]
                Xd, yd, _, urls_d = data[dst]
                # Leakage control: exclude exact URLs present in both datasets
                # from the destination test set. Filter before prediction so the
                # model never evaluates the excluded rows.
                te_mask = ~np.isin(urls_d, list(overlap))
                X_test = Xd.loc[te_mask]
                y_test = yd[te_mask]
                if len(y_test) == 0:
                    raise ValueError(
                        f"No non-overlapping test URLs remain for {src} -> {dst}. "
                        "The two datasets may contain identical URLs."
                    )
                tr = stratified_cap(Xs, ys, a.train_cap, tagged_rng(seed, 'cross', src))
                clf = make_model(m, seed).fit(Xs.iloc[tr], ys[tr])
                scores = clf.predict_proba(X_test)[:, 1]
                rows.append({"protocol": "cross", "train": src, "test": dst,
                             "model": m, "seed": seed, "fold": -1,
                             "test_rows_after_overlap_removal": len(y_test),
                             **evaluate(y_test, scores)})
        print(f"seed {seed} done")

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(out / "results_raw.csv", index=False)
    metrics = [c for c in raw_df.columns
               if c not in {"protocol", "train", "test", "model", "seed", "fold",
                            "test_rows_after_overlap_removal"}]
    per_seed = (raw_df.groupby(["protocol", "train", "test", "model", "seed"])[metrics]
                .mean().reset_index())
    summ = per_seed.groupby(["protocol", "train", "test", "model"])[metrics].agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.reset_index().to_csv(out / "results_summary.csv", index=False)

    # feature shift: KS statistic per feature and class
    rng = np.random.default_rng(0)
    shift = []
    for cls, label in [(0, "legitimate"), (1, "phishing")]:
        parts = []
        for name in names:
            X, y, _, _ = data[name]
            ix = np.where(y == cls)[0]
            parts.append(X.iloc[rng.choice(ix, min(len(ix), 20000), replace=False)])
        for col in parts[0].columns:
            shift.append({"class": label, "feature": col,
                         "ks": calculate_ks_statistic(parts[0][col], parts[1][col])})
    pd.DataFrame(shift).sort_values(["class", "ks"], ascending=[True, False]) \
        .to_csv(out / "feature_shift_ks.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        s = summ.reset_index()
        s["setting"] = s["protocol"] + ": " + s["train"] + "→" + s["test"]
        piv = s.pivot(index="setting", columns="model", values="f1_mean")
        piv.plot(kind="bar", figsize=(8, 4), ylim=(0, 1))
        plt.ylabel("F1 (phishing = positive, threshold 0.5)")
        plt.tight_layout()
        plt.savefig(out / "f1_within_vs_cross.png", dpi=200)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)
    print("Done. Outputs in", out)


if __name__ == "__main__":
    main()
