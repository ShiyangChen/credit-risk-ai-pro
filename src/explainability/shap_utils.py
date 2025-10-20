from __future__ import annotations
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def shap_summary(artifacts, X, out_png='reports/shap_summary.png', max_display=20):
    # KernelExplainer for model-agnostic explanation
    background = shap.sample(X, 200, random_state=0)
    f = lambda X_: artifacts['calibrator'].transform(
        artifacts['pipeline'].predict_proba(pd.DataFrame(X_, columns=X.columns))[:,1]
    )
    explainer = shap.KernelExplainer(f, background)
    sample_X = X.sample(min(len(X), 500), random_state=0)
    sv = explainer.shap_values(sample_X)
    plt.figure()
    shap.summary_plot(sv, sample_X, show=False, max_display=max_display)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
