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


def get_paper(paper_id: str) -> PaperRecord:
    if paper_id in {WDBC_PAPER["paper_id"], "wdbc", "demo"}:
        return WDBC_PAPER
    raise KeyError(f"Unknown paper id: {paper_id}")
