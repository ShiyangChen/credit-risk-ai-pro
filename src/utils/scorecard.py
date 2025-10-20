from __future__ import annotations
import numpy as np
import pandas as pd

def proba_to_score(p, pdo=20, base_odds=50, base_score=600):
    p = np.clip(p, 1e-6, 1-1e-6)
    odds = (1-p)/p
    factor = pdo/np.log(2)
    return base_score + factor*np.log(odds/base_odds)

def export_scorecard(df: pd.DataFrame, p_col='pd', path='reports/scorecard.csv'):
    df[['pd']].assign(score=proba_to_score(df[p_col].values)).to_csv(path, index=False)
    return path
