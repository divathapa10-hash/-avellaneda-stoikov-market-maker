"""
Convert Binance aggTrades CSV file(s) into mid.csv and trades.csv for calibrate_backtest.py.

Usage: python prepare_aggtrades.py OUT_PREFIX day1.csv [day2.csv ...]
  e.g. python prepare_aggtrades.py ada ADAUSDT-aggTrades-2026-12-01.csv ADAUSDT-aggTrades-2026-12-02.csv
  -> ada_mid.csv, ada_trades.csv   (unzip the Binance .zip files first)

aggTrades has no order book, so the mid price is a PROXY:
  ask proxy = price of the last buyer-initiated trade, bid proxy = price of the last seller-initiated trade,
  mid = their average. It uses only trades strictly BEFORE each moment (no look-ahead).
"""
import sys
import numpy as np, pandas as pd

COLS = ["agg_id", "price", "qty", "first_id", "last_id", "time", "buyer_maker", "best_match"]


def read_one(path):
    with open(path) as f:
        has_header = f.readline()[0].isalpha()
    d = pd.read_csv(path, header=0 if has_header else None, names=COLS if not has_header else None)
    if has_header: d.columns = COLS
    d["buyer_maker"] = d["buyer_maker"].astype(str).str.lower().eq("true")
    t = d["time"].astype("int64")
    unit = 1e6 if t.median() > 1e15 else 1e3 if t.median() > 1e12 else 1.0   # microseconds / ms / seconds
    d["time"] = t / unit
    return d[["time", "price", "qty", "buyer_maker"]]


def main(prefix, paths):
    d = pd.concat([read_one(p) for p in paths]).sort_values("time", kind="stable").reset_index(drop=True)
    d["side"] = np.where(d.buyer_maker, "sell", "buy")        # buyer was maker => seller was the aggressor
    last_bid = d.price.where(d.side == "sell").ffill()
    last_ask = d.price.where(d.side == "buy").ffill()
    mid_incl = (last_bid + last_ask) / 2                       # state after this trade
    d["mid"] = mid_incl.shift(1)                               # state BEFORE this trade
    trades = d.dropna(subset=["mid"])[["time", "mid", "price", "side"]]

    sec = np.floor(d.time).astype(int)
    end_of_sec = mid_incl.groupby(sec).last()
    grid = pd.RangeIndex(sec.min(), sec.max() + 1)
    mid = end_of_sec.reindex(grid).ffill().shift(1).dropna()   # value at second t = state at end of t-1
    mid_df = pd.DataFrame({"time": mid.index.values, "mid": mid.values})

    trades.to_csv(f"{prefix}_trades.csv", index=False); mid_df.to_csv(f"{prefix}_mid.csv", index=False)

    # ---- sanity report ----
    days = (d.time.max() - d.time.min()) / 86400
    per_min = len(d) / ((d.time.max() - d.time.min()) / 60)
    sigma = np.diff(mid_df.mid.values).std()
    half_spread = (last_ask - last_bid).abs().median() / 2
    print(f"{len(d):,} trades over {days:.2f} days = {per_min:.1f} trades/min; {d.price.nunique()} distinct prices")
    print(f"price range {d.price.min():.6g} to {d.price.max():.6g}; per-second sigma {sigma:.3g}; proxy half-spread {half_spread:.3g}")
    if per_min < 20 or days < 3:
        print("WARNING: very few trades and/or too short a period; calibrated k and sigma will be unreliable.")
    g = half_spread / (5 * sigma**2 * 600) if sigma > 0 else float("nan")
    print(f"gamma scale hint (5 units of inventory shifts the quote by one half-spread over a 600s session): ~{g:.3g}")
    print(f"try gamma at about 0.25x, 1x, 4x of that. Then: python calibrate_backtest.py {prefix}_mid.csv {prefix}_trades.csv GAMMA 600")


if __name__ == "__main__":
    if len(sys.argv) < 3: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
