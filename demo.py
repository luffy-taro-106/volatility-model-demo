"""Run the volatility regression model on generated data."""
import numpy as np
import torch

from model import Trainer


def main():
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    moneyness = rng.uniform(0.75, 1.25, 4096)
    maturity = rng.uniform(0.03, 1.0, 4096)
    features = np.column_stack((moneyness, maturity))
    volatility = (
        0.17 + 0.7 * (moneyness - 1) ** 2 + 0.035 * np.sqrt(maturity)
        + rng.normal(0, 0.009, len(maturity))
    )
    split = 3072
    trainer = Trainer(input_dim=2, epochs=10, batch_size=256)
    trainer.train(features[:split], volatility[:split])
    print(trainer.evaluate(features[split:], volatility[split:]))


if __name__ == "__main__":
    main()
