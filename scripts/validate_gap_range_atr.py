"""Does overnight gap / range relative to ATR tell whether the cash session expands or contracts?

Usage (optionally pass symbols, e.g. USTEC):
    uv run --no-project --with pandas python scripts/validate_gap_range_atr.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
CFG = {
    "DE40": ("Europe/Berlin", "09:00", "17:30"),
    "US30": ("America/New_York", "09:30", "16:00"),
    "USTEC": ("America/New_York", "09:30", "16:00"),
}
ATR_N = 14
OR_MIN = 30
BAR_MIN = 5
PREDICTORS = ["gap", "overnight", "opening", "prev"]
LABELS = {
    "gap": "|gap| / ATR",
    "overnight": "overnight range / ATR",
    "opening": f"first {OR_MIN} min range / ATR",
    "prev": "prior day range / ATR",
}


def load(sym, tz):
    df = pd.concat([pd.read_csv(f) for f in sorted((DATA / sym / "M5").glob("*.csv"))])
    df = df.drop_duplicates("time", keep="last")
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time")
    ny = (df["time"] - pd.Timedelta(hours=7)).dt.tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="NaT"
    )
    df = df[ny.notna().values]
    df.index = pd.DatetimeIndex(ny.dropna()).tz_convert(tz)
    return df


def daily_features(sym):
    tz, o, c = CFG[sym]
    df = load(sym, tz)
    o_t, c_t = pd.Timestamp(o).time(), pd.Timestamp(c).time()
    expected = int((pd.Timestamp(c) - pd.Timestamp(o)).total_seconds() / 60 / BAR_MIN)
    last_slot = (pd.Timestamp(c) - pd.Timedelta(minutes=BAR_MIN)).time()
    or_bars = OR_MIN // BAR_MIN

    t = df.index.time
    in_sess = (t >= o_t) & (t < c_t)
    rows, dropped = [], 0
    prev_close_ts = None
    for day, s in df[in_sess].groupby(df[in_sess].index.date):
        complete = (
            s.index[0].time() == o_t
            and s.index[-1].time() == last_slot
            and len(s) >= 0.95 * expected
        )
        if not complete:
            dropped += 1
            prev_close_ts = None
            continue
        row = {
            "day": pd.Timestamp(day),
            "open": s.open.iloc[0],
            "close": s.close.iloc[-1],
            "range": s.high.max() - s.low.min(),
            "or": s.high.iloc[:or_bars].max() - s.low.iloc[:or_bars].min(),
            "rest": s.high.iloc[or_bars:].max() - s.low.iloc[or_bars:].min(),
            "rest_move": abs(s.close.iloc[-1] - s.open.iloc[or_bars]),
            "on": np.nan,
        }
        if prev_close_ts is not None:
            on = df[(df.index > prev_close_ts) & (df.index < s.index[0])]
            if len(on) >= 60:
                row["on"] = on.high.max() - on.low.min()
        prev_close_ts = s.index[-1]
        rows.append(row)

    d = pd.DataFrame(rows).set_index("day")
    d["atr"] = d["range"].rolling(ATR_N).mean().shift(1)
    d["gap"] = (d["open"] - d["close"].shift(1)).abs() / d["atr"]
    d["overnight"] = d["on"] / d["atr"]
    d["opening"] = d["or"] / d["atr"]
    d["prev"] = d["range"].shift(1) / d["atr"]
    d["day_ratio"] = d["range"] / d["atr"]
    d["rest_ratio"] = d["rest"] / d["atr"]
    d["efficiency"] = d["rest_move"] / d["rest"]
    # consecutive sessions only (a skipped holiday would distort gap and prior-day range)
    days = d.index.to_series().diff().dt.days
    consecutive = (days == 1) | ((days == 3) & (d.index.day_of_week == 0))
    d = d[consecutive].dropna(subset=PREDICTORS + ["atr"])
    return d, dropped


def rank(a):
    return pd.Series(a).rank().values


def partial_spearman(x, y, controls):
    """Spearman correlation of x and y after removing what the controls explain."""
    X = np.column_stack([np.ones(len(x))] + [rank(c) for c in controls])
    rx, ry = rank(x), rank(y)
    ex = rx - X @ np.linalg.lstsq(X, rx, rcond=None)[0]
    ey = ry - X @ np.linalg.lstsq(X, ry, rcond=None)[0]
    return np.corrcoef(ex, ey)[0, 1]


def block_bootstrap_ci(fn, n, block=5, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    starts_max = n - block + 1
    out = []
    for _ in range(reps):
        starts = rng.integers(0, starts_max, size=int(np.ceil(n / block)))
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        out.append(fn(idx))
    return np.percentile(out, [2.5, 97.5])


def report(sym):
    d, dropped = daily_features(sym)
    n = len(d)
    print(f"\n=== {sym}: {n} sessions {d.index[0].date()} .. {d.index[-1].date()} "
          f"({dropped} incomplete sessions dropped) ===")
    print(f"expansion days (session range > ATR{ATR_N}): {100 * (d.day_ratio > 1).mean():.0f}%   "
          f"median session range/ATR {d.day_ratio.median():.2f}")

    print("\nTerciles of each predictor -> outcome")
    print(f"{'predictor':28s} {'bucket':5s} {'pred median':>11s} {'day range/ATR':>13s} "
          f"{'% expansion':>11s} {'rest range/ATR':>14s} {'efficiency':>10s}")
    for p in PREDICTORS:
        b = pd.qcut(d[p], 3, labels=["low", "mid", "high"])
        for name, g in d.groupby(b, observed=True):
            print(f"{LABELS[p]:28s} {name:5s} {g[p].median():11.2f} {g.day_ratio.median():13.2f} "
                  f"{100 * (g.day_ratio > 1).mean():10.0f}% {g.rest_ratio.median():14.2f} "
                  f"{g.efficiency.median():10.2f}")

    print("\nRank correlation with the range of the REST of the session (after the first "
          f"{OR_MIN} min), points")
    print(f"{'predictor':28s} {'raw':>6s} {'partial':>8s} {'95% CI':>16s} {'1st half':>9s} {'2nd half':>9s}")
    y = np.log(d["rest"].values)
    ctrl_names = ["atr", "prev"]
    half = n // 2
    for p in PREDICTORS:
        x = d[p].values
        controls = [d[c].values for c in ctrl_names if c != p]
        raw = partial_spearman(x, y, [])
        part = partial_spearman(x, y, controls)
        ci = block_bootstrap_ci(
            lambda i: partial_spearman(x[i], y[i], [c[i] for c in controls]), n
        )
        h1 = partial_spearman(x[:half], y[:half], [c[:half] for c in controls])
        h2 = partial_spearman(x[half:], y[half:], [c[half:] for c in controls])
        print(f"{LABELS[p]:28s} {raw:6.2f} {part:8.2f}   [{ci[0]:5.2f}, {ci[1]:5.2f}] {h1:9.2f} {h2:9.2f}")

    print("\nOut-of-sample classification: thresholds from the first half, applied to the second half")
    tr, te = d.iloc[:half], d.iloc[half:]
    base = (te.day_ratio > 1).mean()
    print(f"second-half base rate of expansion days: {100 * base:.0f}% ({len(te)} sessions)")
    for p in PREDICTORS:
        lo, hi = tr[p].quantile([1 / 3, 2 / 3])
        low, high = te[te[p] <= lo], te[te[p] >= hi]
        print(f"{LABELS[p]:28s} low third: {100 * (low.day_ratio > 1).mean():3.0f}% expansion (n={len(low)})   "
              f"high third: {100 * (high.day_ratio > 1).mean():3.0f}% (n={len(high)})")
    med_on, med_or = tr["overnight"].median(), tr["opening"].median()
    both_hi = te[(te.overnight > med_on) & (te.opening > med_or)]
    both_lo = te[(te.overnight <= med_on) & (te.opening <= med_or)]
    for name, g in [("overnight AND opening above first-half median", both_hi),
                    ("overnight AND opening below first-half median", both_lo)]:
        print(f"{name}: {100 * (g.day_ratio > 1).mean():3.0f}% expansion, "
              f"median rest range/ATR {g.rest_ratio.median():.2f} (n={len(g)})")
    print(f"second-half median rest range/ATR: {te.rest_ratio.median():.2f}")
    return d


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for sym in (sys.argv[1:] or list(CFG)):
        report(sym)
