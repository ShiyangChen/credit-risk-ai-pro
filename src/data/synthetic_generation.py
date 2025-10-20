from __future__ import annotations
import numpy as np
import pandas as pd

def generate_synthetic_credit(n: int = 40000, months: int = 24, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    origination_month = rng.integers(0, months, size=n)
    age = rng.normal(40, 10, n).clip(18, 75)
    income = np.exp(rng.normal(10.5, 0.5, n))
    dti = rng.beta(2, 8, n) * 0.8
    utilization = rng.beta(2.5, 2.5, n)
    delinquency_12m = rng.poisson(0.3, n)
    num_accounts = rng.integers(1, 25, n)
    fico_like = (rng.normal(680, 60, n)).clip(450, 850)
    employment_length = (rng.integers(0, 30, n)).astype(float)
    region = rng.choice(['NE','MW','S','W'], size=n, p=[0.2,0.25,0.35,0.2])
    macro_unemp = np.clip(rng.normal(5.0 + 0.05*origination_month, 1.0, n), 2, 12)

    z = (
        -0.015*(fico_like-680)
        + 2.2*dti
        + 1.1*utilization
        + 0.35*delinquency_12m
        - 0.000002*(income-60000)
        - 0.02*(employment_length-5)
        + 0.12*(macro_unemp-5)
    )
    region_map = {'NE': -0.05, 'MW': 0.0, 'S': 0.05, 'W': -0.02}
    z += np.vectorize(region_map.get)(region)

    p = 1/(1+np.exp(-(-1.2 + z)))
    default = rng.binomial(1, p)

    df = pd.DataFrame({
        'origination_month': origination_month,
        'age': age,
        'income': income,
        'dti': dti,
        'utilization': utilization,
        'delinquency_12m': delinquency_12m,
        'num_accounts': num_accounts,
        'fico_like': fico_like,
        'employment_length': employment_length,
        'region': region,
        'macro_unemp': macro_unemp,
        'default': default.astype(int)
    })
    return df
