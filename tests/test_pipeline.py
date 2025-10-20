from src.data.synthetic_generation import generate_synthetic_credit
from src.models.training import train_and_calibrate

def test_train_runs():
    df = generate_synthetic_credit(n=5000, months=12, seed=1)
    artifacts, _ = train_and_calibrate(df, random_state=1)
    assert 'pipeline' in artifacts and 'calibrator' in artifacts
    assert artifacts['metrics']['roc_auc'] > 0.6
