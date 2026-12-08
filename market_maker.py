"""
Avellaneda-Stoikov (2008) market making simulation.

Compares the inventory-aware strategy against a naive symmetric strategy
that quotes a fixed spread around the mid price.

Run:  python market_maker.py
Needs: numpy, matplotlib
"""
import numpy as np
import matplotlib.pyplot as plt

# ---- Parameters (close to the 2008 paper's simulation setup) ----
S0 = 100.0      # starting mid price
SIGMA = 2.0     # volatility (price units per sqrt(time))
T = 1.0         # one trading session
N_STEPS = 200   # time steps per session
GAMMA = 0.1     # risk aversion
K = 1.5         # how fast fill probability decays with distance from mid
A = 140.0       # base order arrival rate
DT = T / N_STEPS


def avg_as_spread():
    """Average total spread the AS strategy quotes over the session."""
    t = np.linspace(0, T, N_STEPS, endpoint=False)
    spread = GAMMA * SIGMA**2 * (T - t) + (2 / GAMMA) * np.log(1 + GAMMA / K)
    return spread.mean()


def simulate(strategy, rng, record=False):
    """
    Run one session. strategy is 'as' or 'symmetric'.
    Returns final pnl, final inventory (and the full path if record=True).
    """
    s, q, cash = S0, 0, 0.0
    fixed_spread = avg_as_spread()
    path = {"t": [], "s": [], "bid": [], "ask": [], "r": [], "q": []}

    for i in range(N_STEPS):
        t = i * DT

        if strategy == "as":
            r = s - q * GAMMA * SIGMA**2 * (T - t)
            spread = GAMMA * SIGMA**2 * (T - t) + (2 / GAMMA) * np.log(1 + GAMMA / K)
        else:
            r = s
            spread = fixed_spread

        bid, ask = r - spread / 2, r + spread / 2

        # Fill intensity decays exponentially with distance from the mid price
        lam_bid = A * np.exp(-K * max(s - bid, 0))
        lam_ask = A * np.exp(-K * max(ask - s, 0))
        if rng.random() < 1 - np.exp(-lam_bid * DT):   # someone sells to us
            q += 1
            cash -= bid
        if rng.random() < 1 - np.exp(-lam_ask * DT):   # someone buys from us
            q -= 1
            cash += ask

        if record:
            for k_, v in zip(path, [t, s, bid, ask, r, q]):
                path[k_].append(v)

        s += SIGMA * np.sqrt(DT) * rng.standard_normal()  # mid price moves

    pnl = cash + q * s  # mark remaining inventory to the final mid
    return (pnl, q, path) if record else (pnl, q)


def run(n_sims=2000, seed=0):
    rng = np.random.default_rng(seed)
    results = {}
    for strat in ("as", "symmetric"):
        out = np.array([simulate(strat, rng) for _ in range(n_sims)])
        results[strat] = out
    return results


if __name__ == "__main__":
    results = run()
    print(f"{'strategy':<12}{'mean PnL':>10}{'std PnL':>10}{'std inventory':>16}")
    for strat, out in results.items():
        print(f"{strat:<12}{out[:, 0].mean():>10.2f}{out[:, 0].std():>10.2f}{out[:, 1].std():>16.2f}")

    # --- Plot 1: one example AS session ---
    _, _, p = simulate("as", np.random.default_rng(3), record=True)
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})
    ax[0].plot(p["t"], p["s"], label="mid price", color="black")
    ax[0].plot(p["t"], p["r"], label="reservation price", ls=":", color="gray")
    ax[0].plot(p["t"], p["ask"], label="ask", color="red", alpha=0.7)
    ax[0].plot(p["t"], p["bid"], label="bid", color="green", alpha=0.7)
    ax[0].set_ylabel("price"); ax[0].legend()
    ax[1].step(p["t"], p["q"], color="steelblue")
    ax[1].axhline(0, color="gray", lw=0.5)
    ax[1].set_ylabel("inventory"); ax[1].set_xlabel("time (one session)")
    plt.tight_layout(); plt.savefig("example_session.png", dpi=150)

    # --- Plot 2: PnL and inventory distributions ---
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for strat, out in results.items():
        ax[0].hist(out[:, 0], bins=40, alpha=0.6, label=strat)
        ax[1].hist(out[:, 1], bins=30, alpha=0.6, label=strat)
    ax[0].set_title("Final PnL"); ax[1].set_title("Final inventory")
    ax[0].legend(); plt.tight_layout(); plt.savefig("distributions.png", dpi=150)
