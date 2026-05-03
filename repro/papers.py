"""Hardcoded demo paper: WDBC logistic regression.

Source: medRxiv 2025.12.23.25342946v1
"A Fast and Interpretable Logistic Regression Framework for Breast Tumor
Classification Using the Wisconsin Diagnostic Dataset"
"""
from __future__ import annotations

from typing import TypedDict


class Claim(TypedDict):
    id: str
    text: str
    metric: str
    value: float
    tolerance_pct: float


class PaperRecord(TypedDict):
    paper_id: str
    title: str
    url: str
    dataset: str
    methodology: str
    claims: list[Claim]


WDBC_PAPER: PaperRecord = {
    "paper_id": "medrxiv-wdbc-2025",
    "title": (
        "A Fast and Interpretable Logistic Regression Framework for Breast "
        "Tumor Classification Using the Wisconsin Diagnostic Dataset"
    ),
    "url": "https://www.medrxiv.org/content/10.64898/2025.12.23.25342946v1",
    "dataset": "Breast Cancer Wisconsin Diagnostic (sklearn.datasets.load_breast_cancer)",
    "methodology": (
        "Stratified 80/20 train/test split on 569 samples with 30 continuous "
        "features. StandardScaler fit on training set then applied to test set. "
        "scikit-learn LogisticRegression with default L2 regularisation, "
        "max_iter=10000. Evaluate on the 114-sample held-out test set."
    ),
    "claims": [
        {
            "id": "C1",
            "text": "Test accuracy of 98.25% on the held-out 114-sample test set.",
            "metric": "accuracy",
            "value": 0.9825,
            "tolerance_pct": 5.0,
        },
        {
            "id": "C2",
            "text": "ROC-AUC of 0.9954 on the held-out test set.",
            "metric": "roc_auc",
            "value": 0.9954,
            "tolerance_pct": 5.0,
        },
        {
            "id": "C3",
            "text": "Only 2 misclassifications on the 114-sample test set.",
            "metric": "misclassifications",
            "value": 2,
            "tolerance_pct": 50.0,
        },
    ],
}


DIGITS_PAPER: PaperRecord = {
    "paper_id": "alpaydin-digits-1998",
    "title": (
        "Optical Recognition of Handwritten Digits (Alpaydin & Kaynak, "
        "1998) — UCI ML Repository baseline"
    ),
    "url": "https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits",
    "dataset": (
        "UCI Optical Recognition of Handwritten Digits: 1,797 8x8 "
        "grayscale digit images, 10 classes (digits 0-9), 64 integer "
        "features per image (each in 0-16). Loadable directly from "
        "sklearn.datasets.load_digits — no network required."
    ),
    "methodology": (
        "Stratified 75/25 train/test split (random_state=42) on the 1,797 "
        "samples, giving a 1,347-sample train set and a 450-sample test "
        "set. Fit StandardScaler on the training pixels and apply to the "
        "test set. Train scikit-learn LogisticRegression (default L2, "
        "lbfgs solver, max_iter=5000, random_state=42). Report top-1 "
        "accuracy, macro F1, and absolute error count on the 450-sample "
        "test set. Expected: ~97-98% accuracy (well above the ~94% "
        "k-NN baseline reported in the original UCI dataset description)."
    ),
    "claims": [
        {
            "id": "C1",
            "text": (
                "Logistic regression on standardised UCI digits hits "
                "~97.5% top-1 test accuracy."
            ),
            "metric": "accuracy",
            "value": 0.975,
            "tolerance_pct": 3.0,
        },
        {
            "id": "C2",
            "text": (
                "Macro-F1 on the 10-class test set is ~0.975 (close to "
                "accuracy due to a balanced class distribution)."
            ),
            "metric": "macro_f1",
            "value": 0.975,
            "tolerance_pct": 3.0,
        },
        {
            "id": "C3",
            "text": (
                "No more than ~15 misclassified samples on the "
                "450-sample test set."
            ),
            "metric": "errors",
            "value": 10,
            "tolerance_pct": 60.0,
        },
    ],
}


def get_paper(paper_id: str) -> PaperRecord:
    if paper_id in {WDBC_PAPER["paper_id"], "wdbc", "demo"}:
        return WDBC_PAPER
    if paper_id in {
        DIGITS_PAPER["paper_id"],
        "digits", "uci-digits", "mnist8", "cifar", "cifar10", "cifar-10",
    }:
        return DIGITS_PAPER
    raise KeyError(f"Unknown paper id: {paper_id}")


def normalise_paper(raw: dict, source_url: str) -> PaperRecord:
    """Coerce the Reader's JSON output into a strict PaperRecord."""
    import hashlib

    title = str(raw.get("title") or "Untitled paper").strip()
    dataset = str(raw.get("dataset") or "unknown dataset").strip()
    methodology = str(raw.get("methodology") or "").strip()
    raw_claims = raw.get("claims") or []

    claims: list[Claim] = []
    for i, c in enumerate(raw_claims, start=1):
        try:
            value = float(c.get("value"))
        except (TypeError, ValueError):
            continue
        metric = str(c.get("metric") or "").strip()
        if not metric:
            continue
        try:
            tol = float(c.get("tolerance_pct", 5.0))
        except (TypeError, ValueError):
            tol = 5.0
        claims.append({
            "id": str(c.get("id") or f"C{i}"),
            "text": str(c.get("text") or f"{metric}={value}"),
            "metric": metric,
            "value": value,
            "tolerance_pct": tol,
        })

    paper_id = "p_" + hashlib.sha1(
        (source_url + title).encode("utf-8")
    ).hexdigest()[:10]

    return {
        "paper_id": paper_id,
        "title": title,
        "url": source_url,
        "dataset": dataset,
        "methodology": methodology,
        "claims": claims,
    }
