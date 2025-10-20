import argparse, yaml, os, json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from src.data.synthetic_generation import generate_synthetic_credit
from src.models.training import train_and_calibrate, predict_proba
from src.explainability.shap_utils import shap_summary
from src.utils.psi import psi
from src.utils.fairness import group_metrics

def tune_threshold(y, p, objective='f1', approval_gain=1.0, default_cost=5.0):
    ts = np.linspace(0.05, 0.95, 19)
    best_t, best_val = 0.5, -1e9
    for t in ts:
        yhat = (p>=t).astype(int)
        if objective=='f1':
            from sklearn.metrics import f1_score
            val = f1_score(y, yhat)
        else:
            approvals = (yhat==1)
            val = approvals.mean()*approval_gain - ( (y==1) & approvals ).mean()*default_cost
        if val > best_val:
            best_val, best_t = val, t
    return best_t, best_val

def main(cfg):
    os.makedirs("reports", exist_ok=True)
    df = generate_synthetic_credit(n=cfg['n_samples'], months=cfg['train_test_months'][1], seed=cfg['seed'])
    artifacts, (X_test, y_test, p_test) = train_and_calibrate(df, model_type=cfg['model']['type'], random_state=cfg['seed'])

    shap_n = min(cfg['report']['shap_samples'], len(X_test))
    shap_summary(artifacts, X_test.sample(shap_n, random_state=cfg['seed']), out_png="reports/shap_summary.png")

    thr, val = tune_threshold(y_test, p_test, cfg['threshold']['objective'],
                              cfg['threshold']['profit_params']['approval_gain'],
                              cfg['threshold']['profit_params']['default_cost'])
    fairness_df = group_metrics(y_test, p_test, groups=X_test[cfg['report']['fairness_group']], threshold=thr)
    fairness_df.to_csv("reports/fairness.csv", index=False)

    early = df[df['origination_month']<6].drop(columns=['default'])
    recent = df[df['origination_month']>=18].drop(columns=['default'])
    p_early = predict_proba(artifacts, early)
    p_recent = predict_proba(artifacts, recent)
    ks = ks_2samp(p_early, p_recent).statistic
    psi_val = psi(p_early, p_recent)
    with open("reports/drift.json","w") as f:
        json.dump({'psi': float(psi_val), 'ks': float(ks)}, f, indent=2)

    with open("reports/threshold.json","w") as f:
        json.dump({'threshold': float(thr), 'objective_value': float(val)}, f, indent=2)

    print("Reports generated: SHAP, fairness.csv, drift.json, threshold.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg)
