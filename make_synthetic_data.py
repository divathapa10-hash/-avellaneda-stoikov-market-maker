"""Create a fake trades file in the format calibrate_backtest.py expects.
Real data should have the same columns: time (seconds), mid, price, side."""
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
SEC, SIGMA, RATE, K = 20000, 0.02, 3.0, 20.0   # truth we want to recover
mid = 100 + np.cumsum(SIGMA * rng.standard_normal(SEC))
rows = []
for t in range(SEC):
    for _ in range(rng.poisson(RATE)):
        d = rng.exponential(1 / K)
        side = rng.choice(["buy", "sell"])
        rows.append((t + rng.random(), mid[t], mid[t] + d if side == "buy" else mid[t] - d, side))
pd.DataFrame(rows, columns=["time", "mid", "price", "side"]).to_csv("trades_synthetic.csv", index=False)
pd.DataFrame({"time": np.arange(SEC), "mid": mid}).to_csv("mid_synthetic.csv", index=False)
print("true sigma", SIGMA, "true k", K, "true A", RATE * K)
