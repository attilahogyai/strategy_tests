"""Is the rest of the cash session less choppy after a wide open?

Usage (optionally pass symbols, e.g. USTEC):
    uv run --no-project --with pandas python scripts/validate_open_width_vs_chop.py
"""
import sys

import numpy as np
import pandas as pd

from validate_gap_range_atr import ATR_N, BAR_MIN, CFG, OR_MIN, block_bootstrap_ci, load, partial_spearman

MEASURES = {
    "er": "efficiency ratio  |net| / path   (low = chop)",
    "net_range": "net move / range                  (low = chop)",
    "cross": "crosses of running session mean   (high = chop)",
    "inside": "share of bars closing inside OR   (high = stuck)",
}


def daily(sym):
    tz, o, c = CFG[sym]
    df = load(sym, tz)
    o_t, c_t = pd.Timestamp(o).time(), pd.Timestamp(c).time()
    expected = int((pd.Timestamp(c) - pd.Timestamp(o)).total_seconds() / 60 / BAR_MIN)
    last_slot = (pd.Timestamp(c) - pd.Timedelta(minutes=BAR_MIN)).time()
    k = OR_MIN // BAR_MIN
    t = df.index.time
    s_all = df[(t >= o_t) & (t < c_t)]
    rows = []
    for day, s in s_all.groupby(s_all.index.date):
        if not (s.index[0].time() == o_t and s.index[-1].time() == last_slot and len(s) >= 0.95 * expected):
            continue
        rest = s.iloc[k:]
        or_hi, or_lo = s.high.iloc[:k].max(), s.low.iloc[:k].min()
        start = rest.open.iloc[0]
        close = rest.close.values
        path = np.abs(np.diff(np.concatenate([[start], close]))).sum()
        net = abs(close[-1] - start)
        rng = rest.high.max() - rest.low.min()
        tp = ((s.high + s.low + s.close) / 3).values
        mean = np.cumsum(tp) / np.arange(1, len(tp) + 1)
        side = np.sign(s.close.values - mean)[k:]
        side = side[side != 0]
        rows.append({
            "day": pd.Timestamp(day),
            "range": s.high.max() - s.low.min(),
            "or": or_hi - or_lo,
            "er": net / path,
            "net_range": net / rng,
            "cross": int((np.diff(side) != 0).sum()),
            "inside": ((rest.close <= or_hi) & (rest.close >= or_lo)).mean(),
        })
    d = pd.DataFrame(rows).set_index("day")
    d["atr"] = d["range"].rolling(ATR_N).mean().shift(1)
    d["opening"] = d["or"] / d["atr"]
    return d.dropna(subset=["atr"])


def report(sym):
    d = daily(sym)
    n = len(d)
    print(f"\n=== {sym}: {n} sessions {d.index[0].date()} .. {d.index[-1].date()} ===")
    er_lo, er_hi = d.er.quantile([1 / 3, 2 / 3])
    print(f"choppy day = efficiency ratio in the lowest third of all days (< {er_lo:.3f}); "
          f"trend day = highest third (> {er_hi:.3f})")
    b = pd.qcut(d.opening, 3, labels=["quiet", "middle", "wide"])
    print(f"{'open':7s} {'n':>4s} {'ER med':>7s} {'% choppy':>9s} {'% trend':>8s} {'net/range':>10s} "
          f"{'crosses':>8s} {'inside OR':>10s}")
    for name, g in d.groupby(b, observed=True):
        print(f"{name:7s} {len(g):4d} {g.er.median():7.3f} {100 * (g.er < er_lo).mean():8.0f}% "
              f"{100 * (g.er > er_hi).mean():7.0f}% {g.net_range.median():10.2f} {g.cross.median():8.0f} "
              f"{100 * g.inside.median():9.0f}%")
    print("rank correlation of first-30-min range/ATR with each measure (ATR level controlled)")
    x, atr = d.opening.values, d.atr.values
    half = n // 2
    for m, label in MEASURES.items():
        y = d[m].values
        r = partial_spearman(x, y, [atr])
        ci = block_bootstrap_ci(lambda i: partial_spearman(x[i], y[i], [atr[i]]), n)
        h1 = partial_spearman(x[:half], y[:half], [atr[:half]])
        h2 = partial_spearman(x[half:], y[half:], [atr[half:]])
        print(f"  {label:50s} {r:6.2f}  [{ci[0]:5.2f}, {ci[1]:5.2f}]  halves {h1:5.2f} / {h2:5.2f}")


if __name__ == "__main__":
    for sym in (sys.argv[1:] or list(CFG)):
        report(sym)
