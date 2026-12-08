"""
Avellaneda-Stoikov market maker on real 1-minute order book snapshots.
Needs columns: system_time, midpoint, spread.

Fill rule (a PROXY, see README): a bid quoted at time t is filled during minute t+1 only if the
end-of-minute best bid is strictly below it; asks symmetric. 1-minute snapshots contain no
individual trades, so intraminute touches are missed and cancellations can look like fills.

Method: calibrate sigma, k on the FIRST half of the data, choose gamma on that half too,
then evaluate once on the SECOND half (out-of-sample).

Usage: python real_data_backtest.py ADA_1min.csv [fee_bps=0]
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

TICK = 0.0001     # price tick
Q = 1000          # ADA per clip (1 unit of inventory = 1000 ADA)
SESSION = 60      # minutes per session; inventory is flattened at the end


def load(path):
    df = pd.read_csv(path, usecols=["system_time", "midpoint", "spread"])
    df["t"] = pd.to_datetime(df["system_time"])
    df = df.sort_values("t").reset_index(drop=True)
    df["bid"] = df.midpoint - df.spread / 2
    df["ask"] = df.midpoint + df.spread / 2
    return df


def calibrate(df):
    mid = df.midpoint.values
    sigma = np.diff(mid).std()                      # USD per sqrt(minute)
    R = np.concatenate([mid[:-1] - df.bid.values[1:],   # how far the best bid fell below the prior mid
                        df.ask.values[1:] - mid[:-1]])  # how far the best ask rose above it
    grid = np.arange(0.0004, 0.0041, 0.0002)
    p = np.array([(R > d).mean() for d in grid])    # P(price crosses a quote at distance d in 1 min)
    lam = -np.log(1 - p)                            # fill rate per minute
    ok = (p > 0.003) & (p < 0.9)
    y = np.log(lam[ok]); slope, icpt = np.polyfit(grid[ok], y, 1)
    r2 = 1 - ((y - (icpt + slope * grid[ok])) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return dict(sigma=sigma, k=-slope, A=np.exp(icpt), r2=r2, grid=grid, p=p, ok=ok)


def as_spread(tau, gamma, sig, k):
    return gamma * sig**2 * tau + (2 / gamma) * np.log(1 + gamma / k)


def run(df, par, strategy, gamma, fee_bps=0.0, sigs=None):
    mid, bid, ask = df.midpoint.values, df.bid.values, df.ask.values
    sig, k, f = par["sigma"], par["k"], fee_bps / 1e4
    fixed = np.mean([as_spread(tau, gamma, sig, k) for tau in range(1, SESSION + 1)])
    n = len(df) // SESSION * SESSION
    q, cash, qb, qa = 0, 0.0, None, None
    pnl, inv, nfill = [], [], 0
    for i in range(n):
        j = i % SESSION
        if j > 0:                                   # settle quotes placed at i-1
            if bid[i] < qb: q += 1; cash -= qb * Q * (1 + f); nfill += 1
            if ask[i] > qa: q -= 1; cash += qa * Q * (1 - f); nfill += 1
        if j == SESSION - 1:                        # flatten by crossing the spread, then reset
            if q > 0: cash += q * Q * bid[i] * (1 - f)
            elif q < 0: cash -= -q * Q * ask[i] * (1 + f)
            pnl.append(cash); inv.append(abs(q)); q, cash = 0, 0.0
            continue
        tau = SESSION - j
        if strategy == "as":
            sg = sig if sigs is None else sigs[i]
            r = mid[i] - q * gamma * sg**2 * tau
            spr = as_spread(tau, gamma, sg, k)
        else:
            r, spr = mid[i], fixed
        qb = np.floor((r - spr / 2) / TICK) * TICK
        qa = np.ceil((r + spr / 2) / TICK) * TICK
    return np.array(pnl), nfill / len(pnl)


def summarize(name, pnl, fills):
    sh = pnl.mean() / pnl.std() if pnl.std() > 0 else np.nan
    print(f"{name:<12}{pnl.mean():>10.2f}{pnl.std():>10.2f}{sh:>9.3f}{fills:>13.1f}{len(pnl):>10}")
    return sh


def rolling_sigma(df, par, window=240):
    """Trailing per-minute sigma using only PAST data (shifted by one row)."""
    r = pd.Series(np.diff(df.midpoint.values, prepend=df.midpoint.values[0]))
    return r.rolling(window, min_periods=60).std().shift(1).fillna(par["sigma"]).values


def placebo(df, seed):
    """Pure random walk with the same sigma and spreads: any 'edge' or loss here comes from the fill rule, not the data."""
    rng = np.random.default_rng(seed)
    sg = np.diff(df.midpoint.values).std()
    mid = df.midpoint.iloc[0] + np.cumsum(np.r_[0, sg * rng.standard_normal(len(df) - 1)])
    out = pd.DataFrame({"midpoint": mid, "spread": df.spread.values})
    out["bid"], out["ask"] = mid - out.spread / 2, mid + out.spread / 2
    return out


if __name__ == "__main__":
    df = load(sys.argv[1]); fee = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    half = len(df) // 2
    cal, test = df.iloc[:half].reset_index(drop=True), df.iloc[half:].reset_index(drop=True)
    par = calibrate(cal); real_test_sigma = np.diff(test.midpoint.values).std()
    print(f"data: {df.t.min():%Y-%m-%d} to {df.t.max():%Y-%m-%d}, {len(df)} rows; calibration {len(cal)}, test {len(test)}")
    print(f"calibrated on first half: sigma={par['sigma']:.5f}  k={par['k']:.0f}/USD  A={par['A']:.3f}/min  "
          f"(log-linear fit R^2={par['r2']:.3f});  fee={fee} bps")
    print(f"realized sigma in TEST half = {real_test_sigma:.5f}  ({real_test_sigma/par['sigma']:.2f}x the calibrated value)\n")

    gammas = [0.1, 0.5, 1, 2, 5, 10]
    print("Choosing gamma on the CALIBRATION half by maximizing (mean PnL - std PnL).")
    print("(mean/std was my first criterion; it is misleading when the mean is negative, so I replaced it.)")
    best = None
    for g in gammas:
        p, _ = run(cal, par, "as", g, fee); sc = p.mean() - p.std()
        print(f"  gamma={g:<5} mean={p.mean():8.2f} std={p.std():7.2f} score={sc:8.2f}")
        if best is None or sc > best[1]: best = (g, sc)
    g = best[0]; print(f"  -> chosen gamma = {g}\n")

    sigs_test = rolling_sigma(df, par)[half:]
    hdr = f"{'strategy':<22}{'mean PnL':>10}{'std':>9}{'fills/sess':>12}{'sessions':>10}"
    print("OUT-OF-SAMPLE (second half), USD per 60-min session, 1000-ADA clips:"); print(hdr)
    pa, fa = run(test, par, "as", g, fee);                  pr, fr = run(test, par, "as", g, fee, sigs_test)
    pb, fb = run(test, par, "sym", g, fee)
    for name, p, f in [("AS (static sigma)", pa, fa), ("AS (rolling sigma)", pr, fr), ("symmetric", pb, fb)]:
        print(f"{name:<22}{p.mean():>10.2f}{p.std():>9.2f}{f:>12.1f}{len(p):>10}")
    for name, p in [("AS static", pa), ("AS rolling", pr)]:
        d = p - pb; print(f"  {name} minus symmetric: mean {d.mean():+.2f} USD/session (std error {d.std()/np.sqrt(len(d)):.2f})")

    print("\nSensitivity to gamma on test half (not used for selection):")
    for gg in gammas:
        p1, _ = run(test, par, "as", gg, fee); p2, _ = run(test, par, "as", gg, fee, sigs_test)
        print(f"  gamma={gg:<5} static: mean={p1.mean():8.2f} std={p1.std():7.2f} | rolling: mean={p2.mean():8.2f} std={p2.std():7.2f}")

    pl = [run(placebo(test, sd), par, "sym", g, fee)[0] for sd in range(5)]
    pl = np.concatenate(pl)
    print(f"\nPLACEBO (pure random walk, same sigma & spreads, symmetric quotes): mean {pl.mean():.2f} USD/session, std {pl.std():.2f}")
    print("If real-data PnL is similar to the placebo, the data shows no edge beyond what the fill rule itself produces.")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    gr, p, ok = par["grid"], par["p"], par["ok"]
    ax[0].semilogy(gr, -np.log(1 - p), "o", label="empirical (calibration half)")
    ax[0].semilogy(gr[ok], par["A"] * np.exp(-par["k"] * gr[ok]), "-", label=f"A·exp(-kδ), k={par['k']:.0f}")
    ax[0].set_xlabel("quote distance from mid (USD)"); ax[0].set_ylabel("fills per minute"); ax[0].legend(fontsize=8)
    for lab, pp in [(f"AS static σ (γ={g})", pa), ("AS rolling σ", pr), ("symmetric", pb)]: ax[1].plot(np.cumsum(pp), label=lab)
    ax[1].set_xlabel("session (out-of-sample)"); ax[1].set_ylabel("cumulative PnL (USD)"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig("real_data_results.png", dpi=150)
