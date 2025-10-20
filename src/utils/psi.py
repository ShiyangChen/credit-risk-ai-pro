from __future__ import annotations
import numpy as np

def psi(expected, actual, bins=10):
    eps = 1e-6
    cuts = np.linspace(0,1,bins+1)
    e_hist,_ = np.histogram(expected, bins=cuts)
    a_hist,_ = np.histogram(actual, bins=cuts)
    e = e_hist/np.sum(e_hist) + eps
    a = a_hist/np.sum(a_hist) + eps
    return float(np.sum((a-e)*np.log(a/e)))
