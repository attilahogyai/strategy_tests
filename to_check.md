No single proxy is clearly more robust than moving averages; the gain comes from combining signals that fail differently.

# Price-based

- Time-series momentum: sign of the 6–12 month return. Simple, well documented, and close kin to MAs.
- Donchian breakouts: new N-day highs or lows.
- ADX or efficiency ratio: measures trend strength versus chop, not direction.
- Hurst exponent: trending versus mean-reverting, but noisy on short windows.

# Volatility

- Realised volatility level: bull phases tend to be low-vol, bear phases high-vol.
- VIX term structure: backwardation signals stress.

# Cross-sectional and macro

- Breadth: percentage of constituents above their 200-day average, or the advance/decline line. It often diverges before the index turns.
- Credit spreads: high-yield versus Treasuries.
- Yield curve, and cyclicals versus defensives.

# Statistical

- Hidden Markov or regime-switching models: infer regimes from returns and volatility. Elegant, but they overfit easily and the regime labels shift as new data arrives.

Most of those proxies are built for daily-to-monthly horizons. Intraday, noise and costs dominate, so few carry over unchanged.

# Carry over poorly

- Time-series momentum, credit spreads and the yield curve work over weeks to months and say little about the next few hours.
- Hurst and HMMs are too noisy on intraday bars.

# Work intraday, adapted

- Higher-timeframe trend as a filter: use the daily trend for bias and take intraday entries only in that direction. This is the most common approach.
- VWAP (checked below): price above a rising VWAP is the intraday equivalent of a moving-average filter.
- Opening range breakout: a break of the first 15–60 minute range often sets the day's direction.
- Intraday momentum: the first half-hour's return tends to predict the last half-hour's, a documented effect in index futures and ETFs.
- Intraday breadth (not testable here, see below): TICK and advancing versus declining volume separate trend days from chop days.
- Volatility and range (checked below): overnight gap size and range relative to ATR show whether the day is expanding or contracting.
- Time of day: trends concentrate at the open and close, and midday tends to mean-revert.

# Checked on the CFD data

Checked on 2026-12-14 against the bars in `data/` (DE40, US30, USTEC; MT5 CFDs with no tick data and no real volume).

- Sessions: cash hours only, 09:00–17:30 Frankfurt for DE40 and 09:30–16:00 New York for US30 and USTEC.
- ATR: the average cash-session range of the prior 14 sessions.
- Independence: US30 and USTEC move together, so the results cover roughly two markets, not three.
- Direction (whether the day goes up or down) is tested only in the last section, on M5 moving averages.

## VWAP without real volume: usable

M1 data, about 135 sessions per symbol.

- `real_volume` is 0 on every bar, so a true VWAP cannot be built from this data.
- Tick-volume VWAP and an unweighted session average (TWAP) are nearly the same line. The median gap between them is 1.4% of the day's range on DE40, 1.1% on US30 and 0.3% on USTEC.
- The filter "price above the line, and the line higher than 15 minutes ago" gives the same answer for both on 97.7% (DE40), 97.9% (US30) and 99.4% (USTEC) of M1 bars. Either version works.
- Anchor at the cash open, not at the broker's day rollover.
- Tick volume is fairly flat: the first 30 minutes carry 8–11% of session tick volume against 6–8% of the bars. Real futures volume is probably more concentrated at the open, so a true VWAP would likely sit closer to the opening prices. Not measured.
- Not tested: VWAP from futures volume (FDAX, YM, NQ), which is the only route to a true VWAP.

## Volatility and range: partly holds

M5 data: 424 DE40, 322 US30 and 406 USTEC sessions, spring 2025 to late 2026. An expansion day is a cash session whose range exceeds ATR, which happens on 40–44% of days. Script: [scripts/validate_gap_range_atr.py](scripts/validate_gap_range_atr.py).

Share of expansion days when the predictor is in its lowest third versus its highest third:

| Predictor (÷ ATR) | DE40 | US30 | USTEC |
|---|---|---|---|
| Overnight gap size | 39% → 47% | 34% → 45% | 35% → 51% |
| Overnight range | 29% → 54% | 34% → 52% | 24% → 56% |
| First 30 min range | 25% → 61% | 24% → 65% | 18% → 70% |
| Prior day's range | 28% → 50% | 30% → 50% | 29% → 52% |

- Gap size is the weakest. The middle third breaks the pattern on DE40 (35%) and US30 (53%), and its rank correlation with the rest of the session's range is only 0.11–0.15.
- Overnight range and first-30-minute range are real signals: rank correlations of 0.21–0.35 with the rest-of-session range, positive on all three symbols and in both halves of the sample.
- The first-30-minute row is partly mechanical, because that range is part of the day's range. Excluding it, the median rest-of-session range still rises from 0.61–0.76 ATR after a quiet open to 0.85–0.98 ATR after a wide one.
- Prior day's range is unstable on US30: correlation 0.29 in the first half of the sample, 0.01 in the second.
- Out of sample it is a tilt, not a classifier. With first-half medians applied to the second half, days with both overnight and first-30-minute range above median expanded 55–69% of the time, against a base rate of 41–45%. Days with both below expanded 19–35% of the time (only 20–50 sessions).
- Fixed thresholds drift. On US30 the first-half cut-offs put only 22 of 161 second-half sessions in the low third for overnight range, so a rolling percentile would be safer than a fixed level.

USTEC first 30 minutes in detail (quiet = below 0.38 ATR, wide = above 0.54 ATR; typical values):

| | Quiet open | Wide open |
|---|---|---|
| First 30 min range | 0.30 ATR | 0.66 ATR |
| Extra range added afterwards | 0.40 ATR | 0.53 ATR |
| Full-session range | 0.68 ATR | 1.25 ATR |
| Days where the rest of the session alone exceeds ATR | 15% | 47% |

Both kinds of open get extended. A wide open leads to a bigger day mostly because it starts bigger, and partly because it keeps moving a little more.

## Open width and chop: no link

M5 data: 431 DE40, 336 US30 and 423 USTEC sessions. Chop is measured on the rest of the session after the first 30 minutes, using the efficiency ratio (net move to the close ÷ total distance travelled bar to bar). A choppy day is in the lowest third of all days on that ratio and a trend day in the highest third, so the base rate for each is 33%. Script: [scripts/validate_open_width_vs_chop.py](scripts/validate_open_width_vs_chop.py).

| Share of days, quiet → wide open | DE40 | US30 | USTEC |
|---|---|---|---|
| Choppy days | 35% → 32% | 39% → 28% | 34% → 34% |
| Trend days | 34% → 38% | 27% → 40% | 33% → 35% |

- DE40 and USTEC are flat: rank correlations of 0.01 and 0.02 between open width and the efficiency ratio.
- US30 shows a hint that is not reliable: correlation 0.10 with a confidence interval that includes zero, and only in the second half of the sample.
- Net move ÷ range and the number of crosses of the running session average show no consistent link either.
- After a wide open, later bars close inside the opening range more often (24–32% rising to 35–44%), mostly because a wide opening range is a bigger box to fall back into.
- Width predicts how far the market moves, not how cleanly. Swings are larger in points on wide-open days, but chop is not more frequent.

## Intraday breadth: not testable here

TICK is the NYSE TICK index (stocks ticking up minus stocks ticking down). It cannot be derived from CFD bars and needs an external feed.

## M5 moving averages at the open: no direction signal

M5 data: 429 DE40, 335 US30 and 423 USTEC sessions. Script: [scripts/test_ma_open_bias.py](scripts/test_ma_open_bias.py).

- Setup: simple moving averages of 20, 50, 100 and 200 M5 closes, overnight bars included, read from the last bar that closed before the cash open.
- Trade: buy or sell at the open of the first cash bar, exit 1 h, 2 h or 3 h later or at the session close. Short is the mirror of long; each trade pays the entry bar's spread.
- Signals:
  - price above or below each average;
  - number of averages price is above (0–4);
  - each pair of averages in order (20 over 50, and so on);
  - full stack: price > 20 > 50 > 100 > 200, or the reverse.
- "Follow" test: long when the signal is bullish, short when bearish; returns in ATR units.

Results:

- Win rates are 46–54% for every single-average signal, exit time and symbol.
- 1 of 156 follow tests reaches p<0.05, where chance alone gives about 8.
- Pooled over the three symbols, the largest above-versus-below difference is SMA100 to the close, t = 1.4.
- Nothing replicates across symbols. USTEC "price above SMA100 or SMA200, hold to close" makes about +6% ATR per trade, positive in both halves (t ≈ 1.8). On US30, nearly the same market, the same signals make +0.3–0.5%.
- Signs flip between symbols: price above SMA20 is slightly bullish on DE40 but slightly bearish on US30 and USTEC.

One lead, contrarian: on USTEC, opening under a full bear stack and buying the open won often.

| USTEC bear-stack days | Days | Long win, 1 h | Long win, 3 h | Long win, close |
|---|---|---|---|---|
| First half | 22 | 73% | 64% | 68% |
| Second half | 29 | 69% | 76% | 66% |

- It holds in both halves, which no other signal does, but it was picked after looking at many cells and rests on about 50 days.
- It does not carry over: US30 shows it only in the first half, and on DE40 bear-stack days fall further in the second half.
- Most likely a bounce after an overnight sell-off, not a trend signal. Needs new data before it is trusted.

Caveats:

- 200 M5 bars cover only about 17 hours, so none of these is a true higher-timeframe trend.
- Costs are slightly optimistic: the M5 `spread` is probably the bar's minimum, and spreads are often wider at the open.
- Not tested: daily or H1 moving averages, which would be the real higher-timeframe version.
