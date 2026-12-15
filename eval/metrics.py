"""Segmentation, classification, and 2x2 factorial interaction metrics (Eqs. 3-13 to 3-20, 3-27)."""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from sklearn.metrics import average_precision_score, roc_auc_score


def _extract_boundary_4conn(mask: np.ndarray) -> np.ndarray:
    """Four-neighbor foreground boundary pixels."""
    struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    eroded = binary_erosion(mask, structure=struct, border_value=0)
    return mask & (~eroded)


def compute_hd95(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    """95th-percentile Hausdorff distance in pixels with grid-diagonal penalty on empty masks."""
    h, w = gt_bin.shape
    diag = math.hypot(h, w)
    if not np.any(pred_bin) or not np.any(gt_bin):
        return diag
    b_pred = _extract_boundary_4conn(pred_bin)
    b_gt = _extract_boundary_4conn(gt_bin)
    dt_gt = distance_transform_edt(~b_gt)
    dt_pred = distance_transform_edt(~b_pred)
    d_pred_to_gt = dt_gt[b_pred]
    d_gt_to_pred = dt_pred[b_gt]
    return float(max(np.percentile(d_pred_to_gt, 95), np.percentile(d_gt_to_pred, 95)))


def compute_segmentation_metrics(
    pred_probs: np.ndarray, gt_masks: np.ndarray, threshold: float = 0.5, include_hd95: bool = True
) -> Dict[str, float]:
    """Per-image averaged segmentation metrics over [N, H, W] arrays."""
    dices, ious, precs, recs, specs, hd95s = [], [], [], [], [], []
    empty_preds = 0
    for prob, gt in zip(pred_probs, gt_masks):
        p = prob >= threshold
        g = gt >= 0.5
        if not np.any(p):
            empty_preds += 1
            dices.append(0.0)
            ious.append(0.0)
            precs.append(0.0)
            recs.append(0.0)
            tn = float(np.sum((~p) & (~g)))
            specs.append(tn / max(float(np.sum(~g)), 1.0))
            if include_hd95:
                hd95s.append(math.hypot(*g.shape))
            continue

        tp = float(np.sum(p & g))
        fp = float(np.sum(p & (~g)))
        fn = float(np.sum((~p) & g))
        tn = float(np.sum((~p) & (~g)))

        dices.append(2.0 * tp / max(2.0 * tp + fp + fn, 1.0))
        ious.append(tp / max(tp + fp + fn, 1.0))
        precs.append(tp / max(tp + fp, 1.0))
        recs.append(tp / max(tp + fn, 1.0))
        specs.append(tn / max(tn + fp, 1.0))
        if include_hd95:
            hd95s.append(compute_hd95(p, g))

    return {
        "dice": float(np.mean(dices)),
        "iou": float(np.mean(ious)),
        "seg_precision": float(np.mean(precs)),
        "seg_recall": float(np.mean(recs)),
        "seg_specificity": float(np.mean(specs)),
        "hd95": float(np.mean(hd95s)) if include_hd95 else float("nan"),
        "empty_pred_count": int(empty_preds),
    }


def compute_classification_metrics(
    probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    """Image-level classification metrics (Eqs. 3-17 to 3-20)."""
    y_true = labels.astype(int)
    y_pred = (probs >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
    bal_acc = 0.5 * (sens + spec)

    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, probs)) if has_both else float("nan")
    ap = float(average_precision_score(y_true, probs)) if has_both else float("nan")

    return {
        "accuracy": float(acc),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(prec),
        "f1": float(f1),
        "balanced_accuracy": float(bal_acc),
        "roc_auc": roc_auc,
        "ap": ap,
    }


def factorial_interaction_contrast(m3: float, m4: float, m5: float, m6: float) -> float:
    """2x2 factorial interaction contrast Delta_int = (m6 - m5) - (m4 - m3) (Eq. 3-27)."""
    return (m6 - m5) - (m4 - m3)
