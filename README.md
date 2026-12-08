# Market Making with Avellaneda-Stoikov

Implementation and evaluation of the Avellaneda & Stoikov (2008) inventory-aware
market making model, compared against a fixed-spread baseline.

## Files
| File | Purpose |
|---|---|
| `market_maker.py` | Monte Carlo simulation of the model (2,000 sessions per strategy) |
| `sweep.py` | Sweeps risk aversion γ; produces the return-vs-risk plot |
| `calibrate_backtest.py` | Estimates σ, A, k from trade-level data and backtests both strategies |
| `prepare_aggtrades.py` | Converts Binance aggTrades files into the `mid.csv` / `trades.csv` format (mid is a proxy built from trade prices) |
| `real_data_backtest.py` | Real-data run on 1-minute order book snapshots (train/test split, rolling σ, placebo test) |
| `make_synthetic_data.py` | Generates test data in the expected input format |

## The model
Reservation price `r = s − q·γ·σ²·(T−t)` shifts quotes against current inventory `q`.
Total spread `γσ²(T−t) + (2/γ)·ln(1+γ/k)`. Quotes are `r ± spread/2`. Fill intensity is
assumed to be `λ(δ) = A·e^(−kδ)` where δ is distance from the mid price.

## Results (simulation, paper-like parameters)
| Strategy | Mean PnL | Std PnL | Std final inventory |
|---|---|---|---|
| Avellaneda-Stoikov (γ=0.1) | 57.2 | 6.4 | 3.0 |
| Fixed symmetric spread | 61.1 | 12.8 | 8.0 |

AS gives up about 6% of mean PnL for about half the PnL variance and far lower inventory risk.
Raising γ moves further along that trade-off (see `gamma_sweep.png`).

## Real-data run: ADA, 1-minute order book snapshots
Data: 17,109 snapshots, 2021-04-07 to 2021-04-19 (about 12 days, one asset, one market regime).
First half used to calibrate σ and k and to choose γ; second half used once, out of sample.
Sessions are 60 minutes, 1000-ADA clips, inventory flattened at the end by crossing the spread.

**Fill rule (a proxy):** snapshots contain no individual trades, so a quote is counted as filled only if the
end-of-minute best bid/ask moved strictly through it. This misses intraminute touches and can mistake
cancellations for fills. It also builds in adverse selection: you are only filled after the price has moved
past you.

| Finding | Result |
|---|---|
| Fill rate vs. quote distance is close to exponential (the model's assumption) | log-linear fit R² = 0.997, k ≈ 948 per USD |
| Volatility regime shift | σ in the test half was 2.25x the calibrated value (0.00357 vs 0.00159 USD/√min) |
| Mean PnL, USD/session, test half | AS static σ: -79.2; AS rolling σ: -56.7; symmetric: -62.9 |
| Std of PnL, USD/session | AS static σ: 102.9; AS rolling σ: 77.8; symmetric: 114.1 |
| AS minus symmetric, mean | static: -16.4 (SE 8.1); rolling: +6.2 (SE 9.5), not significant |
| Placebo (random walk, same σ and spreads, symmetric) | -99.7 USD/session |

**How to read this**
- Every strategy loses money, including on a pure random walk, so the loss comes largely from the fill rule and
  the cost of flattening, not from the market. This setup **cannot** show that market making is profitable.
- Inventory-aware quoting with a trailing volatility estimate lowered PnL variance (std 78 vs 114) while the
  mean difference was within noise. With a fixed σ calibrated on a calmer period, the benefit mostly vanished:
  stale volatility undermines the inventory control.
- The chosen γ (10) is the edge of the grid tested, and the effect is strongest only there (see the sensitivity
  table printed by the script). The grid should be extended before trusting it.
- Real-data PnL beat the placebo by about 37 USD/session, which hints at short-term mean reversion in minute-level
  mid prices. This is unexplored and could be noise or microstructure effects.

## Trade-level run: ADAUSDT, one day (PRELIMINARY)
Binance aggTrades for 2026-12-02: 18,244 trades (12.7/min). First 12 hours used to calibrate and pick γ,
last 12 hours (71 ten-minute sessions) used once for testing. Quotes rounded to the 0.0001 tick.
Mid price is a proxy from the last buyer- and seller-initiated trade prices. PnL below is scaled to a 10,000 ADA clip.

| | Mean PnL (USDT/session) | Std PnL | Max abs inventory (clips) |
|---|---|---|---|
| Avellaneda-Stoikov (γ chosen on training half) | -2.9 | 22 | 28 |
| Fixed symmetric spread, same average spread | +9.8 | 43 | 58 |

AS minus symmetric: -12.8 USDT/session, standard error 6.0.

**Reading it:** the inventory-aware strategy halved PnL volatility and peak inventory but earned less on average,
the same trade-off as in simulation. The mean difference is only about 2 standard errors from zero on 71 sessions.

**Why this is weak evidence:**
- One day, one pair. A week or more is needed before drawing conclusions.
- The k fit used only 4 distinct distance bins, because the tick (0.0001) is about 0.07% of the 0.148 price and the
  mid proxy lands on tick multiples. The fitted k (about 15,800 per USDT) implies fill probability decays within less
  than one tick, so the model's continuous-distance assumption is a poor match at this price level.
- The fill rule is optimistic: any trade at or through the quote fills it, with no queue position. With a tick this
  large relative to the spread, queues matter a lot, so the positive symmetric PnL is likely overstated.

## Limitations (important)
- The simulation draws fills from the same exponential model the strategy assumes, so it
  validates the implementation, not the model.
- The trade-level backtester (`calibrate_backtest.py`) assumes any trade through a quote fills it: no queue
  priority, no latency, no fees, fixed size of 1. This overstates profitability. The snapshot backtester
  errs the other way (see above). The truth lies between them; trade-level data would settle it.
- Twelve days of one coin during a strong uptrend is not enough to generalize.
- Adverse selection (price moving against you after a fill) is not modeled yet.
- Parameters are assumed constant over time; real σ and k vary intraday.

## Next steps
Trade-level data (e.g. Binance aggTrades) for realistic fills, fees, a wider γ grid, adverse selection measurement,
more assets and longer periods.


## Data
- ADA 1-minute order book snapshots (April 7-19, 2021): Kaggle dataset "High Frequency Crypto Limit Order Book Data" by martinsn, https://www.kaggle.com/datasets/martinsn/high-frequency-crypto-limit-order-book-data
- ADAUSDT trade data (December 2026): Binance public data, https://data.binance.vision (spot / daily / aggTrades / ADAUSDT)

The data files are not included in this repository.

## Author
Diva Thapa Chhetri
