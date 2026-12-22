# Implied volatility regression

A PyTorch regression model adapted from my NK Securities Challenge work, with a standalone demo built on synthetic data. The demo generates an illustrative volatility surface with a moneyness smile and maturity effect, trains on one split, and reports MSE, RMSE, MAE and R² on a held-out split.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

The challenge dataset and submission files are excluded. Metrics from the generated data measure the demo only.
