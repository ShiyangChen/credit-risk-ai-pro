from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss

def basic_metrics(y_true, p):
    return {
        'roc_auc': float(roc_auc_score(y_true, p)),
        'pr_auc': float(average_precision_score(y_true, p)),
        'brier': float(brier_score_loss(y_true, p))
    }

def ks_statistic(y_true, p):
    pos = np.sort(p[y_true==1])
    neg = np.sort(p[y_true==0])
    if len(pos)==0 or len(neg)==0:
        return float('nan')
    grid = np.linspace(0, 1, 1001)
    from numpy import searchsorted
    cdf_pos = searchsorted(pos, grid, side='right')/len(pos)
    cdf_neg = searchsorted(neg, grid, side='right')/len(neg)
    return float(np.max(np.abs(cdf_pos - cdf_neg)))

def f1_at_threshold(y_true, p, t):
    yhat = (p>=t).astype(int)
    return float(f1_score(y_true, yhat))
