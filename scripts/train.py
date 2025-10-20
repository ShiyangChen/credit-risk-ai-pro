import argparse, yaml, os, json
from src.data.synthetic_generation import generate_synthetic_credit
from src.models.training import train_and_calibrate, hyperparam_search, save_model

def main(cfg):
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    df = generate_synthetic_credit(n=cfg['n_samples'], months=cfg['train_test_months'][1], seed=cfg['seed'])

    params = None
    if cfg['search']['enabled']:
        print("Running hyperparameter search...")
        params, best_auc = hyperparam_search(df, n_trials=cfg['search']['n_trials'], seed=cfg['seed'])
        print("Best params:", params, "AUC:", best_auc)

    artifacts, (_X, _y, _p) = train_and_calibrate(df, model_type=cfg['model']['type'], params=params, random_state=cfg['seed'])

    with open("reports/metrics.json", "w") as f:
        json.dump(artifacts['metrics'], f, indent=2)
    save_model(artifacts, "models/model.joblib")
    print("Saved model to models/model.joblib")
    print("Metrics:", artifacts['metrics'])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg)
