"""Sweep risk aversion gamma and plot the return/risk trade-off."""
import numpy as np
import matplotlib.pyplot as plt
import market_maker as mm

gammas = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]
rows = []
for g in gammas:
    mm.GAMMA = g
    res = mm.run(n_sims=1000, seed=1)["as"]
    rows.append((g, res[:, 0].mean(), res[:, 0].std(), res[:, 1].std()))
    print(f"gamma={g:<5} meanPnL={rows[-1][1]:7.2f} stdPnL={rows[-1][2]:6.2f} stdInv={rows[-1][3]:5.2f}")

mm.GAMMA = 0.1
sym = mm.run(n_sims=1000, seed=1)["symmetric"]
r = np.array(rows)
plt.figure(figsize=(6, 4.5))
plt.plot(r[:, 2], r[:, 1], "o-", label="Avellaneda-Stoikov (varying gamma)")
for g, x, y in zip(r[:, 0], r[:, 2], r[:, 1]):
    plt.annotate(f"γ={g}", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
plt.scatter(sym[:, 0].std(), sym[:, 0].mean(), c="red", label="symmetric baseline")
plt.xlabel("std of PnL (risk)"); plt.ylabel("mean PnL"); plt.legend()
plt.title("Return vs risk"); plt.tight_layout(); plt.savefig("gamma_sweep.png", dpi=150)
