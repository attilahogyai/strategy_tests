# strategy_tests

Bar data for USTEC, US30 and DE40 (see [data/README.md](data/README.md)) and strategy experiments on it.

## Setup

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Decision-tree walk-forward (`tree_walkforward.py`)

Every week a regression tree is grown on the trailing 8 weeks and its leaves are traded on the next week.

```
.venv/bin/python tree_walkforward.py --symbol USTEC            # all three modes
.venv/bin/python tree_walkforward.py --mode insample --side long --every-bar   # loser-leaf filter on a trade-every-bar strategy
.venv/bin/python tree_walkforward.py --mode purge --depth 4 --hold 12 --out results
.venv/bin/python -m pytest -q
```

How a trade works:

- The decision is made at the close of a bar from features known at that close.
- Entry is the next bar's open, exit is the close `--hold` bars after the decision bar (default 12 = 1 hour on M5).
- One position at a time, or a new trade on every signal bar with `--every-bar` (positions then overlap).
- No trade is opened if it would cross the daily break, a weekend or a gap in the data.
- Prices are BID, so a long pays the bar's spread on entry and a short pays it on exit. `--extra-cost` adds slippage or commission in points.
- `--side long` or `--side short` fixes the base trade, so the tree only filters: a leaf is kept if that trade's net result in training is above `--min-edge`, and dropped otherwise.
- `--side best` (default) lets each leaf trade whichever direction did better in training.

Leaf selection (`--mode`):

| Mode | What it does |
| --- | --- |
| `insample` | Regrows the tree every week and trades every leaf that was profitable in the 8 training weeks. |
| `validation` | Grows on the first 6 weeks and keeps only the leaves that were also profitable on the last 2 (`--val-weeks`). |
| `purge` | Keeps a tree for up to `--tree-life` weeks and switches off each leaf that lost money in the week just traded. Regrows when the tree expires or has no leaves left. |

Output columns: `total_pts` and `avg_pts` are net index points, `max_dd_pts` is the largest drop of the trade-by-trade equity curve, `weeks_up` is the share of profitable weeks, and `weekly_sharpe` is annualised from weekly results.

With a fixed side, `unfiltered_trades` and `unfiltered_avg_pts` show the base strategy with no leaf dropped over the same weeks. The filter helps only if `avg_pts` is above `unfiltered_avg_pts`.

`shuffled_mean_pts` and `p_value` come from a baseline that reuses the same trees but shuffles the long/short/flat decisions across each tree's leaves (`--permutations` runs). The p-value is the share of shuffles that did at least as well as the real run, so a large value means the leaf choice added nothing.

Features are in `build_features`: ATR-scaled returns over 1 to 48 bars, distance from the 20/50/200 EMA, RSI, position in the 48-bar and intraday range, volatility and volume ratios, distance from the day's open, hour and weekday (broker time).
