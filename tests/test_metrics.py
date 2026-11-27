from utils.metrics import (
    accuracy,
    confusion_matrix,
    f1_score,
    precision,
    recall,
    roc_auc,
    specificity,
)


def test_confusion_matrix():
    y_true = [1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 1, 0, 1, 0]

    assert confusion_matrix(y_true, y_pred) == (2, 2, 1, 1)


def test_accuracy():
    assert accuracy([1, 1, 0, 0], [1, 0, 0, 0]) == 0.75


def test_precision():
    assert precision([1, 1, 0, 0], [1, 0, 1, 0]) == 0.5


def test_recall():
    assert recall([1, 1, 0, 0], [1, 0, 1, 0]) == 0.5


def test_specificity():
    assert specificity([1, 1, 0, 0], [1, 0, 1, 0]) == 0.5


def test_f1_score():
    assert f1_score([1, 1, 0, 0], [1, 0, 1, 0]) == 0.5


def test_roc_auc():
    y_true = [0, 0, 1, 1]
    y_prob = [0.1, 0.4, 0.35, 0.8]

    assert roc_auc(y_true, y_prob) == 0.75


def test_metrics_handle_missing_classes():
    assert precision([0, 0], [0, 0]) == 0.0
    assert recall([0, 0], [0, 0]) == 0.0
    assert specificity([0, 0], [0, 0]) == 1.0
    assert f1_score([0, 0], [0, 0]) == 0.0
    assert roc_auc([0, 0], [0.2, 0.8]) == 0.0