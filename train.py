"""Train the spam / scam message classifier and export everything the Streamlit app needs.

Data
    * UCI SMS Spam Collection (older SMS, CC BY 4.0)       -> assets/SMSSpamCollection.tsv
    * Modern messages (hand-written, India-style scams and
      genuine bank / delivery / OTP / chat messages)       -> assets/modern_messages.csv

Model
    word + character TF-IDF features -> Logistic Regression.
    Modern messages get a higher sample weight because there are far fewer of them.

Evaluation (kept honest)
    * the UCI test split (20 %)         -> "does it still work on the old data?"
    * a held-out modern test split (25 %) never used for training
    * the old Naive Bayes baseline trained on UCI only, scored on the same modern test split

Run:  python train.py
Outputs: model.pkl, assets/metrics.json, assets/clean_dataset.csv
"""
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"
RAW_PATH = ASSETS / "SMSSpamCollection.tsv"
MODERN_PATH = ASSETS / "modern_messages.csv"
UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

MODERN_WEIGHT = 6.0  # one modern message counts as this many old ones during training
SEED = 42


def load_raw() -> pd.DataFrame:
    """Load the UCI SMS Spam Collection (local copy first, UCI download otherwise)."""
    if RAW_PATH.exists():
        df = pd.read_csv(RAW_PATH, sep="\t", names=["label", "message"])
    else:
        with urllib.request.urlopen(UCI_URL) as resp:
            with zipfile.ZipFile(io.BytesIO(resp.read())) as z:
                with z.open("SMSSpamCollection") as f:
                    df = pd.read_csv(f, sep="\t", names=["label", "message"])
        df.to_csv(RAW_PATH, sep="\t", header=False, index=False)
    return df[["message", "label"]]


def build_model() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, lowercase=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=True)),
    ])
    clf = LogisticRegression(C=10, max_iter=2000, class_weight="balanced")
    return Pipeline([("features", features), ("clf", clf)])


def report_dict(y_true, y_pred) -> dict:
    return classification_report(y_true, y_pred, output_dict=True, zero_division=0)


def main() -> None:
    ASSETS.mkdir(exist_ok=True)

    # ---- load and clean
    uci_raw = load_raw()
    n_raw, n_dupes = len(uci_raw), int(uci_raw.duplicated().sum())
    uci = uci_raw.drop_duplicates().reset_index(drop=True)
    uci["source"] = "uci"

    modern = pd.read_csv(MODERN_PATH)[["message", "label"]].drop_duplicates().reset_index(drop=True)
    modern["source"] = "modern"

    # ---- splits
    u_tr, u_te = train_test_split(uci, test_size=0.2, random_state=SEED, stratify=uci["label"])
    m_tr, m_te = train_test_split(modern, test_size=0.25, random_state=SEED, stratify=modern["label"])

    train = pd.concat([u_tr, m_tr], ignore_index=True)
    test = pd.concat([u_te, m_te], ignore_index=True)
    weights = np.where(train["source"] == "modern", MODERN_WEIGHT, 1.0)

    # ---- fit
    model = build_model()
    model.fit(train["message"], train["label"], clf__sample_weight=weights)

    # ---- baseline: the previous model (CountVectorizer + Naive Bayes, UCI only)
    baseline = make_pipeline(CountVectorizer(), MultinomialNB()).fit(u_tr["message"], u_tr["label"])

    def acc(m, d):
        return float((m.predict(d["message"]) == d["label"]).mean())

    pred_all = model.predict(test["message"])
    report = report_dict(test["label"], pred_all)
    cm = confusion_matrix(test["label"], pred_all, labels=["ham", "spam"])

    # ---- top spam words from the word-level weights
    word_vec = model.named_steps["features"].transformer_list[0][1]
    clf = model.named_steps["clf"]
    n_word = len(word_vec.vocabulary_)
    coef = clf.coef_[0][:n_word]
    vocab = word_vec.get_feature_names_out()
    spam_df = pd.Series(np.asarray(word_vec.transform(train.loc[train["label"] == "spam", "message"]).astype(bool).sum(0)).ravel(),
                        index=vocab)
    keep = (spam_df >= 5).values & np.array([" " not in w and not w.isdigit() and w not in ENGLISH_STOP_WORDS for w in vocab])
    top = pd.Series(coef[keep], index=vocab[keep]).nlargest(12)

    all_clean = pd.concat([uci, modern], ignore_index=True)
    msg_len = all_clean["message"].str.len()

    metrics = {
        "algorithm": "Logistic Regression",
        "vectorizer": "TF-IDF (words + characters)",
        "raw_rows": n_raw,
        "duplicates_removed": n_dupes,
        "total_messages": int(len(all_clean)),
        "class_counts": {k: int(v) for k, v in all_clean["label"].value_counts().items()},
        "train_size": int(len(train)),
        "test_size": int(len(test)),
        "vocab_size": int(n_word),
        "train_accuracy": acc(model, train),
        "test_accuracy": acc(model, test),
        "report": report,
        "confusion_matrix": cm.tolist(),
        "top_spam_words": {w: float(s) for w, s in top.items()},
        "avg_length": {k: float(v) for k, v in msg_len.groupby(all_clean["label"]).mean().items()},
        # honest split-by-source numbers
        "modern_messages": int(len(modern)),
        "uci_messages": int(len(uci)),
        "uci_test_size": int(len(u_te)),
        "modern_test_size": int(len(m_te)),
        "uci_test_accuracy": acc(model, u_te),
        "modern_test_accuracy": acc(model, m_te),
        "baseline_uci_test_accuracy": acc(baseline, u_te),
        "baseline_modern_test_accuracy": acc(baseline, m_te),
        "modern_report": report_dict(m_te["label"], model.predict(m_te["message"])),
        "baseline_modern_report": report_dict(m_te["label"], baseline.predict(m_te["message"])),
        "modern_weight": MODERN_WEIGHT,
    }

    joblib.dump(model, ROOT / "model.pkl")
    (ASSETS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    all_clean.to_csv(ASSETS / "clean_dataset.csv", index=False)

    print(f"UCI messages (de-duplicated)   : {len(uci)}  | modern messages: {len(modern)}")
    print(f"Train / test                   : {len(train)} / {len(test)}")
    print(f"Combined test accuracy         : {metrics['test_accuracy']:.4f}")
    print(f"UCI test   new vs old model    : {metrics['uci_test_accuracy']:.4f} vs {metrics['baseline_uci_test_accuracy']:.4f}")
    print(f"Modern test new vs old model   : {metrics['modern_test_accuracy']:.4f} vs {metrics['baseline_modern_test_accuracy']:.4f}"
          f"  (n={len(m_te)})")
    print(classification_report(test["label"], pred_all, zero_division=0))
    print("Confusion matrix (ham, spam):\n", cm)


if __name__ == "__main__":
    main()
