# credit-risk-ai-pro

Advanced **AI for Risk Management & Credit Analysis** — config-driven training, SHAP, fairness, drift, backtesting, hyperparameter search, scorecarding, and stress testing.

## Quickstart
```bash
pip install -r requirements.txt

# Train with config
python scripts/train.py --config configs/default.yaml

# Backtest (walk-forward)
python scripts/backtest.py --config configs/default.yaml

# Stress test with scenarios
python scripts/stress.py --config configs/default.yaml

# Generate reports (fairness, drift, SHAP)
python scripts/report.py --config configs/default.yaml
```
Artifacts go to `models/` and `reports/`.
