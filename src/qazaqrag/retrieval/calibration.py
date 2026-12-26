"""Calibrates abstention threshold tau strictly on the calibration split (zero holdout leakage)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class CalibrationResult:
    """Result of fitting abstention threshold tau on the calibration split."""

    tau: float
    calibration_f1: float
    calibration_precision: float
    calibration_recall: float
    n_samples: int


def compute_abstention_metrics(
    scores: Sequence[float],
    expected_abstain: Sequence[bool],
    tau: float,
) -> tuple[float, float, float]:
    """Compute binary abstention (precision, recall, f1) at threshold tau."""
    tp = fp = fn = 0
    for score, is_unanswerable in zip(scores, expected_abstain, strict=True):
        pred_abstain = score < tau
        if pred_abstain and is_unanswerable:
            tp += 1
        elif pred_abstain and not is_unanswerable:
            fp += 1
        elif not pred_abstain and is_unanswerable:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def calibrate_abstention_threshold(
    scores: Sequence[float],
    expected_abstain: Sequence[bool],
    min_tau: float = 0.05,
    max_tau: float = 0.95,
    step: float = 0.005,
) -> CalibrationResult:
    """Select tau maximizing abstention F1 strictly on calibration data.

    When multiple thresholds tie at the maximum F1 (forming a plateau between the highest
    unanswerable score and lowest answerable score), picks the midpoint of the optimal plateau
    for maximum generalization margin on the untouched holdout split.
    """
    if len(scores) != len(expected_abstain) or not scores:
        raise ValueError("Calibration scores and labels must be non-empty and equal length")

    best_f1 = -1.0
    best_candidates: list[tuple[float, float, float]] = []

    steps = int(round((max_tau - min_tau) / step)) + 1
    for i in range(steps):
        tau = round(min_tau + i * step, 4)
        prec, rec, f1 = compute_abstention_metrics(scores, expected_abstain, tau)
        if f1 > best_f1 + 1e-9:
            best_f1 = f1
            best_candidates = [(tau, prec, rec)]
        elif abs(f1 - best_f1) <= 1e-9:
            best_candidates.append((tau, prec, rec))

    # Pick midpoint of the optimal F1 plateau for max margin
    mid = best_candidates[len(best_candidates) // 2]
    chosen_tau, chosen_prec, chosen_rec = mid
    return CalibrationResult(
        tau=round(chosen_tau, 4),
        calibration_f1=round(best_f1, 4),
        calibration_precision=round(chosen_prec, 4),
        calibration_recall=round(chosen_rec, 4),
        n_samples=len(scores),
    )
