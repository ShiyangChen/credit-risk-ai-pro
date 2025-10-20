import argparse, yaml, os
import pandas as pd
from src.data.synthetic_generation import generate_synthetic_credit
from src.models.training import train_and_calibrate
from src.utils.metrics import basic_metrics, ks_statistic

def walk_forward_backtest(df, window, step, seed):
    results = []
    max_month = int(df['origination_month'].max())
    start = 0
    while start + window < max_month:
        train_mask = (df['origination_month'] >= start) & (df['origination_month'] < start+window)
        test_mask  = (df['origination_month'] >= start+window) & (df['origination_month'] < start+window+step)
        dtr = df[train_mask]
        dte = df[test_mask]
        if len(dtr)<1000 or len(dte)<500:
            start += step
            continue
        artifacts, (X_test, y_test, p) = train_and_calibrate(dtr, random_state=seed)
        met = basic_metrics(y_test, p)
        met['ks'] = ks_statistic(y_test, p)
        met['train_start'] = int(start)
        met['train_end'] = int(start+window-1)
        met['test_start'] = int(start+window)
        met['test_end'] = int(start+window+step-1)
        results.append(met)
        start += step
    return pd.DataFrame(results)

def main(cfg):
    os.makedirs("reports", exist_ok=True)
    df = generate_synthetic_credit(n=cfg['n_samples'], months=cfg['train_test_months'][1], seed=cfg['seed'])
    res = walk_forward_backtest(df, cfg['backtest']['window'], cfg['backtest']['step'], cfg['seed'])
    res.to_csv("reports/backtest.csv", index=False)
    print(res.tail())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg)
