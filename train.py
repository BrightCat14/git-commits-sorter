import json
import sys
import random
import warnings
import argparse

import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder, FunctionTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

try:
    import cuml
    _HAS_CUML = True
except ImportError:
    _HAS_CUML = False

try:
    import xgboost
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    import catboost
    _HAS_CATBOOST = True
except ImportError:
    _HAS_CATBOOST = False

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

INPUT = "dataset.jsonl"
MODEL_OUT = "model.joblib"

NUMERIC = [
    "files_count", "additions", "deletions",
    "changed_tests", "changed_docs", "changed_source",
    "has_tests", "has_docs",
]

TFIDF_PARAMS = dict(
    max_features=10000,
    ngram_range=(1, 2),
    stop_words=None,
)


def load_data(path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            records.append({
                "text": d["text"],
                "files_count": d["files_count"],
                "additions": d["additions"],
                "deletions": d["deletions"],
                "changed_tests": d["changed_tests"],
                "changed_docs": d["changed_docs"],
                "changed_source": d["changed_source"],
                "has_tests": int(d["has_tests"]),
                "has_docs": int(d["has_docs"]),
                "extensions": " ".join(d["extensions"]),
                "directories": " ".join(d["directories"]),
                "label": d["label"],
            })
    return pd.DataFrame(records)


def build_preprocessor(include_ext=True, include_dir=True):
    transformers = [
        ("num", Pipeline([("scaler", StandardScaler())]), NUMERIC),
        ("txt", Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ]), "text"),
    ]
    if include_ext:
        transformers.append(("ext", Pipeline([
            ("encode", OneHotEncoder(handle_unknown="ignore", max_categories=50)),
        ]), ["extensions"]))
    if include_dir:
        transformers.append(("dir", Pipeline([
            ("encode", OneHotEncoder(handle_unknown="ignore", max_categories=50)),
        ]), ["directories"]))
    return ColumnTransformer(transformers)


def get_classifier(name, use_gpu=False):
    if name == "lr":
        if use_gpu and _HAS_CUML:
            from cuml.linear_model import LogisticRegression
            return LogisticRegression(max_iter=1000, class_weight="balanced")
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1)

    if name == "svm":
        if use_gpu and _HAS_CUML:
            from cuml.svm import LinearSVC
            clf = LinearSVC(class_weight="balanced", max_iter=2000)
        else:
            from sklearn.svm import LinearSVC
            clf = LinearSVC(class_weight="balanced", max_iter=2000, dual="auto")
        return CalibratedClassifierCV(clf, cv=3, method="sigmoid")

    if name == "rf":
        if use_gpu and _HAS_CUML:
            from cuml.ensemble import RandomForestClassifier
            return RandomForestClassifier(n_estimators=200, class_weight="balanced")
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1)

    if name == "cb":
        if not _HAS_CATBOOST:
            print("  catboost not installed, falling back to CPU RandomForest")
            return get_classifier("rf", use_gpu=False)
        from catboost import CatBoostClassifier
        seed = random.SystemRandom().randint(0, 2**31 - 1)
        params = dict(
            iterations=500,
            learning_rate=0.1,
            auto_class_weights="Balanced",
            verbose=100,
            random_seed=seed,
        )
        if use_gpu:
            params["task_type"] = "GPU"
        return CatBoostClassifier(**params)

    if name == "xgb":
        if not _HAS_XGB:
            print("  xgboost not installed, falling back to CPU RandomForest")
            return get_classifier("rf", use_gpu=False)
        from xgboost import XGBClassifier
        params = dict(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.1,
            class_weight="balanced",
            n_jobs=-1,
            verbosity=0,
        )
        if use_gpu:
            params["tree_method"] = "gpu_hist"
        return XGBClassifier(**params)

    raise ValueError(f"unknown classifier: {name}")


NAMES_CPU = ["lr", "svm", "rf", "cb", "xgb"]
NAMES_GPU = ["lr", "svm", "rf", "cb", "xgb"]


from dense_utils import to_dense


def build_model(name, preprocessor, use_gpu=False):
    clf = get_classifier(name, use_gpu=use_gpu)
    steps = [("preprocessor", preprocessor)]
    if use_gpu and name == "svm":
        steps.append(("to_dense", FunctionTransformer(to_dense, validate=False)))
    steps.append(("classifier", clf))
    return Pipeline(steps)


def print_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    header = f"{'':>10}" + "".join(f"{c:>8}" for c in classes)
    print(header)
    for i, row in enumerate(cm):
        label = f"{classes[i]:>10}"
        values = "".join(f"{v:>8}" for v in row)
        print(f"{label}{values}")

    diag = np.diag(cm).astype(float)
    total_per_class = cm.sum(axis=1).astype(float)
    total_per_pred = cm.sum(axis=0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(total_per_class > 0, diag / total_per_class, 0)
        precision = np.where(total_per_pred > 0, diag / total_per_pred, 0)
    print()
    for i, cls in enumerate(classes):
        print(f"  {cls:>10}  prec={precision[i]:.2f}  recall={recall[i]:.2f}")


def run_model(name, X_train, X_test, y_train, y_test, label_enc,
              include_ext=True, include_dir=True, use_gpu=False):
    preprocessor = build_preprocessor(include_ext=include_ext, include_dir=include_dir)
    model = build_model(name, preprocessor, use_gpu=use_gpu)

    tag = name.upper()
    if use_gpu:
        tag += " (GPU)"

    print(f"\n>>> {tag} "
          f"{'(text+num)' if not include_ext and not include_dir else ''}"
          f"{'(+ext)' if include_ext else ''}"
          f"{'(+dir)' if include_dir else ''}")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred, target_names=label_enc.classes_,
                                   output_dict=True)
    acc = report["accuracy"]

    if name == "rf":
        clf = model.named_steps["classifier"]
        if hasattr(clf, "feature_importances_"):
            importances = clf.feature_importances_
            try:
                feature_names = model.named_steps["preprocessor"].get_feature_names_out()
            except AttributeError:
                feature_names = [f"f{i}" for i in range(len(importances))]
            top_k = 20
            top_idx = np.argsort(importances)[-top_k:]
            print(f"\nTop {top_k} features:")
            for i in reversed(top_idx):
                print(f"  {feature_names[i]:.65s}  {importances[i]:.4f}")

    print(classification_report(y_test, y_pred, target_names=label_enc.classes_))
    print_confusion_matrix(y_test, y_pred, label_enc.classes_)

    return acc, model


def tournament(X_train, X_test, y_train, y_test, label_enc, use_gpu=False):
    names = NAMES_GPU if use_gpu else NAMES_CPU
    results = []
    for name in names:
        acc, _ = run_model(name, X_train, X_test, y_train, y_test, label_enc,
                           use_gpu=use_gpu)
        tag = name.upper()
        if use_gpu:
            tag += " (GPU)"
        results.append((tag, acc))

    print("\n" + "=" * 40)
    print("TOURNAMENT RESULTS")
    print("=" * 40)
    for tag, acc in sorted(results, key=lambda x: -x[1]):
        print(f"  {tag:>12}  {acc:.4f}  ({acc*100:.1f}%)")

    best = max(results, key=lambda x: x[1])
    print(f"\n  Winner: {best[0]} ({best[1]*100:.1f}%)")


def parse_args():
    parser = argparse.ArgumentParser(description="Train commit classifier")
    parser.add_argument("model", nargs="?", default="svm",
                        choices=NAMES_CPU,
                        help="Model to train (default: svm)")
    parser.add_argument("--all", action="store_true",
                        help="Run tournament with all models")
    parser.add_argument("--gpu", action="store_true",
                        help="Use GPU acceleration where available")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.gpu:
        print("GPU mode requested")
        if not _HAS_CUML:
            print("  cuML not available (pip install cuml)")
        if not _HAS_XGB:
            print("  XGBoost not available (pip install xgboost)")
        if not _HAS_CATBOOST:
            print("  CatBoost not available (pip install catboost)")

    print(f"Loading {INPUT}...")
    df = load_data(INPUT)
    print(f"Samples: {len(df)}, Classes: {df['label'].nunique()}")

    label_enc = LabelEncoder()
    y = label_enc.fit_transform(df["label"])
    X = df.drop(columns=["label"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if args.all:
        tournament(X_train, X_test, y_train, y_test, label_enc, use_gpu=args.gpu)
    else:
        acc, model = run_model(args.model, X_train, X_test, y_train, y_test,
                               label_enc, use_gpu=args.gpu)
        joblib.dump({"model": model, "label_encoder": label_enc}, MODEL_OUT)
        print(f"\nModel saved to {MODEL_OUT}")


if __name__ == "__main__":
    main()
