"""Evaluation metrics used in the paper, eq. (9) - (14). All in percent."""

import numpy as np


def compute_metrics(pred, gt):
    pred = pred > 0
    gt = gt > 0

    tp = np.sum(pred & gt)
    fp = np.sum(pred & ~gt)
    fn = np.sum(~pred & gt)
    tn = np.sum(~pred & ~gt)
    eps = 1e-8

    return {
        'precision': 100 * tp / (tp + fp + eps),
        'recall':    100 * tp / (tp + fn + eps),
        'error':     100 * (fp + fn) / (tp + fp + tn + fn + eps),
        'dsc':       100 * 2 * tp / (2 * tp + fp + fn + eps),
        'hm':        100 * (fp + fn) / (tp + fn + fp + eps),
        'xor':       100 * (fp + fn) / (tp + fn + eps),
    }
