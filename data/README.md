# Price data

Bar data for USTEC, US30 and DE40, copied from the chart_trader price store (MT5, IC Markets). No tick data.

- `<SYMBOL>/<TF>/*.csv`: columns `time,open,high,low,close,tick_volume,spread,real_volume`.
- `time` is the bar's OPEN in **broker time** (New York + 7 h; switches on US DST dates).
- Prices are BID.
- `spread` is in the symbol's **point**, not price: multiply by `point` from `<SYMBOL>/instrument.json`
  (all three: point 0.01, so a spread of 100 = 1.0 index point).
- Files of one timeframe can overlap in time: concatenate, drop duplicate `time` (keep last), sort.
