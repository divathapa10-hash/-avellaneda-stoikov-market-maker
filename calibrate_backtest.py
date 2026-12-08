"""
Calibrate sigma, A, k from trade-level data on a TRAINING period, choose gamma there, then backtest the
Avellaneda-Stoikov quotes against a fixed-spread baseline on a later TEST period.

Inputs (CSV, see prepare_aggtrades.py):
  mid.csv     columns: time (1 row per second), mid
  trades.csv  columns: time, mid (mid just before the trade), price, side ('buy'/'sell' = aggressor)

Usage: python calibrate_backtest.py mid.csv trades.csv [gamma|auto=auto] [session_s=600] [split=0.5] [tick=0]
  split: fraction of the period used for calibration (0 = use everything, in-sample)
  tick : price tick; quotes are rounded to it (bid down, ask up)
"""
import sys
import numpy as np, pandas as pd


def calibrate(mid, trades):
    sigma = np.diff(mid["mid"].values).std()            # price units per sqrt(second)
    dur = mid["time"].iloc[-1] - mid["time"].iloc[0]
    delta = (trades["price"] - trades["mid"]).abs().values
    bins = np.linspace(0, np.quantile(delta, 0.98), 15)
    counts, edges = np.histogram(delta, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    lam = counts / dur / np.diff(edges) / 2             # density per second per unit distance, per side
    ok = counts > 20
    slope, intercept = np.polyfit(centers[ok], np.log(lam[ok]), 1)
    # fitted line is the density k*A*exp(-k*d), so A = exp(intercept)/k
    return sigma, np.exp(intercept) / -slope, -slope, int(ok.sum())   # sigma, A, k, points used in the fit


def backtest(mid, trades, strategy, gamma, sigma, k, session=3600, fixed_spread=None, tick=0.0):
    m = mid["mid"].values; times = mid["time"].values.astype(int)
    order = np.argsort(trades["time"].values, kind="stable")
    tsec = trades["time"].values[order].astype(np.int64)
    tp = trades["price"].values[order]; is_sell = (trades["side"].values[order] == "sell")
    lo = np.searchsorted(tsec, times, side="left"); hi = np.searchsorted(tsec, times, side="right")
    q, cash, pnls, invs, spreads = 0, 0.0, [], [], []
    for i, t in enumerate(times):
        tau = session - (t % session)
        if strategy == "as":
            r = m[i] - q * gamma * sigma**2 * tau
            spread = gamma * sigma**2 * tau + (2 / gamma) * np.log(1 + gamma / k)
        else:
            r, spread = m[i], fixed_spread
        spreads.append(spread)
        bid, ask = r - spread / 2, r + spread / 2
        if tick:
            bid, ask = np.floor(bid / tick) * tick, np.ceil(ask / tick) * tick
        for x in range(lo[i], hi[i]):
            # optimistic: any trade through our quote fills us (ignores queue priority)
            if is_sell[x] and tp[x] <= bid: q += 1; cash -= bid
            elif (not is_sell[x]) and tp[x] >= ask: q -= 1; cash += ask
        invs.append(q)
        if (t + 1) % session == 0:                      # end of session: flatten at mid
            pnls.append(cash + q * m[i]); q, cash = 0, 0.0
    return np.array(pnls), np.array(invs), np.mean(spreads)


if __name__ == "__main__":
    a = sys.argv
    mid, trades = pd.read_csv(a[1]), pd.read_csv(a[2])
    g_arg = a[3] if len(a) > 3 else "auto"
    session = int(a[4]) if len(a) > 4 else 600
    split = float(a[5]) if len(a) > 5 else 0.5
    tick = float(a[6]) if len(a) > 6 else 0.0

    t0, t1 = mid["time"].iloc[0], mid["time"].iloc[-1]
    if split > 0:
        cut = np.ceil((t0 + (t1 - t0) * split) / session) * session     # session-aligned split
        cal_m, cal_t = mid[mid.time < cut], trades[trades.time < cut]
        tst_m, tst_t = mid[mid.time >= cut], trades[trades.time >= cut]
    else:
        cal_m = tst_m = mid; cal_t = tst_t = trades
    sigma, A, k, npts = calibrate(cal_m, cal_t)
    sig_test = np.diff(tst_m["mid"].values).std()
    print(f"calibration: sigma={sigma:.3g}  A={A:.3g}  k={k:.0f}  (fit used {npts} distance bins)")
    print(f"test-period sigma = {sig_test:.3g} ({sig_test / sigma:.2f}x calibration)")

    if g_arg == "auto":
        hs = np.median((cal_t["price"] - cal_t["mid"]).abs()) or (tick / 2 or 1e-9)
        hint = hs / (5 * sigma**2 * session)               # 5 units of inventory shifts quotes by one half-spread
        print(f"gamma grid = hint {hint:.3g} x [0.1 .. 10]; choosing on the calibration period by max(mean - std)")
        best = None
        for mult in [0.1, 0.25, 0.5, 1, 2, 4, 10]:
            g = hint * mult
            p, _, _ = backtest(cal_m, cal_t, "as", g, sigma, k, session, tick=tick)
            if len(p) == 0: continue
            sc = p.mean() - p.std(); print(f"  gamma={g:9.3g}  mean={p.mean():10.4g} std={p.std():9.4g}  score={sc:10.4g}")
            if best is None or sc > best[1]: best = (g, sc)
        gamma = best[0]; print(f"  -> chosen gamma = {gamma:.3g}")
    else:
        gamma = float(g_arg)

    pa, ia, sp = backtest(tst_m, tst_t, "as", gamma, sigma, k, session, tick=tick)
    ps, is_, _ = backtest(tst_m, tst_t, "sym", gamma, sigma, k, session, fixed_spread=sp, tick=tick)
    print(f"\n{'TEST period' if split > 0 else 'IN-SAMPLE'}:")
    print(f"{'strategy':<10}{'mean PnL':>12}{'std PnL':>12}{'max |inv|':>11}{'sessions':>10}")
    print(f"{'AS':<10}{pa.mean():>12.4g}{pa.std():>12.4g}{abs(ia).max():>11}{len(pa):>10}")
    print(f"{'symmetric':<10}{ps.mean():>12.4g}{ps.std():>12.4g}{abs(is_).max():>11}{len(ps):>10}")
    d = pa - ps
    print(f"AS minus symmetric: mean {d.mean():.4g} per session (std error {d.std() / np.sqrt(len(d)):.4g})")
