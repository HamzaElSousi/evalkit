"""Classification, calibration, and inter-rater agreement metrics (pure stdlib).

Computes:
- Per-class & macro precision / recall / F1 + confusion matrix
- Expected Calibration Error (ECE) & Brier score for confidence-emitting models
- Cost-weighted misclassification loss for asymmetric decision domains
- Cohen's kappa and Spearman rank correlation for judge calibration
"""

from __future__ import annotations

import math
from typing import Iterable

from evalkit.models import ClassMetrics, ClassificationMetrics


def compute_classification_metrics(
    records: list[tuple[str, str, float | None]],
    *,
    cost_matrix: dict[str, dict[str, float]] | None = None,
    ece_bins: int = 10,
) -> ClassificationMetrics | None:
    """Compute classification + calibration metrics from (expected, predicted, confidence) tuples."""
    if not records:
        return None

    labels = sorted({exp for exp, _, _ in records} | {pred for _, pred, _ in records})
    matrix: dict[str, dict[str, int]] = {
        exp: {pred: 0 for pred in labels} for exp in labels
    }

    correct = 0
    total_cost = 0.0
    conf_pairs: list[tuple[float, float]] = []  # (confidence, 1.0 if correct else 0.0)

    for exp, pred, conf in records:
        matrix[exp][pred] += 1
        is_ok = exp == pred
        if is_ok:
            correct += 1
        if cost_matrix is not None:
            total_cost += float(cost_matrix.get(exp, {}).get(pred, 0.0 if is_ok else 1.0))
        if conf is not None:
            c_clamped = max(0.0, min(1.0, float(conf)))
            conf_pairs.append((c_clamped, 1.0 if is_ok else 0.0))

    n = len(records)
    per_class: dict[str, ClassMetrics] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for lbl in labels:
        tp = matrix[lbl][lbl]
        fp = sum(matrix[other][lbl] for other in labels if other != lbl)
        fn = sum(matrix[lbl][other] for other in labels if other != lbl)
        support = tp + fn
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = ClassMetrics(
            precision=prec, recall=rec, f1=f1, support=support
        )
        # Macro averages over classes with actual support in ground truth.
        if support > 0:
            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

    ece: float | None = None
    brier: float | None = None
    if conf_pairs:
        brier = sum((conf - y) ** 2 for conf, y in conf_pairs) / len(conf_pairs)
        bins: list[list[tuple[float, float]]] = [[] for _ in range(ece_bins)]
        for conf, y in conf_pairs:
            idx = min(ece_bins - 1, int(conf * ece_bins))
            bins[idx].append((conf, y))
        ece_acc = 0.0
        m = len(conf_pairs)
        for bucket in bins:
            if not bucket:
                continue
            avg_conf = sum(c for c, _ in bucket) / len(bucket)
            avg_acc = sum(y for _, y in bucket) / len(bucket)
            ece_acc += (len(bucket) / m) * abs(avg_acc - avg_conf)
        ece = ece_acc

    return ClassificationMetrics(
        total=n,
        accuracy=correct / n,
        macro_precision=(sum(precisions) / len(precisions)) if precisions else 0.0,
        macro_recall=(sum(recalls) / len(recalls)) if recalls else 0.0,
        macro_f1=(sum(f1s) / len(f1s)) if f1s else 0.0,
        ece=ece,
        brier_score=brier,
        total_misclassification_cost=total_cost if cost_matrix is not None else None,
        mean_misclassification_cost=(total_cost / n) if cost_matrix is not None else None,
        per_class=per_class,
        confusion_matrix=matrix,
    )


def cohen_kappa(human: Iterable[bool], model: Iterable[bool]) -> float:
    """Binary Cohen's kappa measuring chance-adjusted inter-rater agreement."""
    pairs = list(zip(human, model))
    n = len(pairs)
    if n == 0:
        return 0.0
    tp = sum(1 for h, m in pairs if h and m)
    tn = sum(1 for h, m in pairs if not h and not m)
    fp = sum(1 for h, m in pairs if not h and m)
    fn = sum(1 for h, m in pairs if h and not m)

    po = (tp + tn) / n
    p_yes = ((tp + fn) / n) * ((tp + fp) / n)
    p_no = ((tn + fp) / n) * ((tn + fn) / n)
    pe = p_yes + p_no
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def _rank_average_ties(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation coefficient between two equal-length score lists."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx = _rank_average_ties(xs)
    ry = _rank_average_ties(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return None
    return num / (dx * dy)
