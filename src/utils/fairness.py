from __future__ import annotations
import numpy as np
import pandas as pd
from .metrics import basic_metrics, ks_statistic

def group_metrics(y_true, p, groups: pd.Series, threshold: float=0.5):
    df = pd.DataFrame({'y': y_true, 'p': p, 'g': groups})
    rows = []
    for g, sub in df.groupby('g'):
        met = basic_metrics(sub['y'].values, sub['p'].values)
        ks = ks_statistic(sub['y'].values, sub['p'].values)
        approve = (sub['p']>=threshold).mean()
        bad_rate = sub['y'].mean()
        met.update({'ks': ks, 'approval_rate': float(approve), 'bad_rate': float(bad_rate)})
        met['group'] = g
        rows.append(met)
    out = pd.DataFrame(rows)
    if len(out)>1:
        out['approval_gap_vs_min'] = out['approval_rate'] - out['approval_rate'].min()
        out['bad_rate_gap_vs_min'] = out['bad_rate'] - out['bad_rate'].min()
    return out
