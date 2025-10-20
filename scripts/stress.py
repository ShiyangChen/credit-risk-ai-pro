import argparse, yaml, os
import pandas as pd
from src.data.synthetic_generation import generate_synthetic_credit
from src.models.training import train_and_calibrate, predict_proba
from src.utils.scorecard import export_scorecard

def apply_shocks(df, shocks):
    df2 = df.copy()
    for k,v in shocks.items():
        if k in df2.columns:
            df2[k] = df2[k] + v
    return df2

def main(cfg):
    os.makedirs("reports", exist_ok=True)
    df = generate_synthetic_credit(n=cfg['n_samples'], months=cfg['train_test_months'][1], seed=cfg['seed'])
    artifacts, _ = train_and_calibrate(df, model_type=cfg['model']['type'], random_state=cfg['seed'])

    rows = []
    for name, shocks in cfg['stress']['scenarios'].items():
        shocked = apply_shocks(df, shocks)
        X = shocked.drop(columns=['default'])
        p = predict_proba(artifacts, X)
        total_el = float((p*0.45).sum())
        rows.append({'scenario': name, 'total_expected_loss': total_el})

    out = pd.DataFrame(rows)
    out.to_csv("reports/stress_results.csv", index=False)

    Xb = df.drop(columns=['default'])
    pb = predict_proba(artifacts, Xb)
    export_scorecard(pd.DataFrame({'pd': pb}), path="reports/scorecard.csv")
    print(out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg)
