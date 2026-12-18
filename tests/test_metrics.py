import json

import pandas as pd
import pytest

from triage.backends import RuleBasedBackend
from triage.evaluate import DEFAULT_DATA, compute_metrics, load_dataset, routing_stats, run_predictions
from triage.metrics import accuracy, confusion_matrix, per_class_report
from triage.pipeline import Triager
from triage.schema import CATEGORIES

LABELS = ["a", "b", "c"]
Y_TRUE = ["a", "a", "a", "b", "b", "c"]
Y_PRED = ["a", "a", "b", "b", "c", "c"]


def test_confusion_matrix_counts():
    cm = confusion_matrix(Y_TRUE, Y_PRED, LABELS)
    assert cm.loc["a"].tolist() == [2, 1, 0]
    assert cm.loc["b"].tolist() == [0, 1, 1]
    assert cm.loc["c"].tolist() == [0, 0, 1]
    assert cm.to_numpy().sum() == len(Y_TRUE)


def test_per_class_precision_recall_f1_by_hand():
    report = per_class_report(Y_TRUE, Y_PRED, LABELS)
    # a: TP=2, predicted 2, actual 3
    assert report.loc["a", "precision"] == pytest.approx(1.0)
    assert report.loc["a", "recall"] == pytest.approx(2 / 3)
    assert report.loc["a", "f1"] == pytest.approx(0.8)
    # b: TP=1, predicted 2, actual 2
    assert report.loc["b", "precision"] == pytest.approx(0.5)
    assert report.loc["b", "recall"] == pytest.approx(0.5)
    # c: TP=1, predicted 2, actual 1
    assert report.loc["c", "precision"] == pytest.approx(0.5)
    assert report.loc["c", "recall"] == pytest.approx(1.0)
    assert report.loc["c", "f1"] == pytest.approx(2 / 3)
    assert report.loc["macro avg", "f1"] == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)
    assert report.loc["weighted avg", "support"] == 6


def test_class_never_predicted_has_zero_precision():
    report = per_class_report(["a", "b"], ["a", "a"], ["a", "b"])
    assert report.loc["b", "precision"] == 0.0
    assert report.loc["b", "recall"] == 0.0
    assert report.loc["b", "f1"] == 0.0


def test_accuracy():
    assert accuracy(Y_TRUE, Y_PRED) == pytest.approx(4 / 6)
    assert accuracy([], []) == 0.0


def test_routing_stats_counts_missed_escalations():
    preds = pd.DataFrame({
        "true_category": ["support", "support", "spam", "billing"],
        "pred_category": ["support", "billing", "spam", "spam"],
        "true_urgency": ["high", "low", "low", "low"],
        "true_complaint": [False, True, False, False],
        "route": ["human_review", "approve_draft", "spam_quarantine", "spam_quarantine"],
        "route_reasons": ["high_urgency", "routine", "spam", "spam"],
    })
    stats = routing_stats(preds)
    assert stats["must_reach_human"] == 2
    assert stats["must_reach_human_caught"] == 1
    assert stats["safety_recall"] == 0.5
    assert stats["non_spam_quarantined"] == 1
    assert stats["approve_draft_wrong_category"] == 1
    assert stats["route_reason_counts"] == {"high_urgency": 1, "routine": 1, "spam": 2}


def test_dataset_is_synthetic_and_well_formed():
    df = load_dataset(DEFAULT_DATA)
    assert 40 <= len(df) <= 60
    assert df["synthetic"].all()
    assert df["id"].is_unique
    assert set(df["category"]) == set(CATEGORIES)
    assert set(df["urgency"]) <= {"low", "medium", "high"}


def test_rules_evaluation_runs_end_to_end():
    df = load_dataset(DEFAULT_DATA)
    metrics = compute_metrics(run_predictions(df, Triager(RuleBasedBackend())))
    assert metrics["n"] == len(df)
    assert metrics["fallbacks"] == 0
    assert 0.0 <= metrics["category_accuracy"] <= 1.0
    json.dumps(metrics)  # must be serialisable for results/metrics_rules.json
