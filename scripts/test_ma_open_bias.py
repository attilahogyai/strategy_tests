"""Do M5 moving averages at the cash open predict the direction of the next 1h / 2h / 3h / to-close?

Trade: enter at the open of the first cash bar, exit at the open of the bar 1h, 2h, 3h later, or at
the close of the last cash bar. Long and short are mirror images (short = -long), each charged one
spread (the entry bar's `spread`, which on M5 bars is likely the bar's minimum, so costs are optimistic).

Signal state is taken from M5 bars that CLOSED before the cash open (the 09:25 / 08:55 bar):
  - price (that bar's close) above / below SMA 20, 50, 100, 200 of M5 closes (overnight bars included)
  - number of SMAs price is above (0..4)
  - stack: bull = close > SMA20 > SMA50 > SMA100 > SMA200, bear = the reverse, else mixed
  - pairwise SMA order (20>50, 50>200, ...)

Returns are in units of ATR (mean cash-session range of the prior 14 sessions) so that days and
symbols are comparable. "Follow" = long when the state is bullish, short when bearish.

Usage (optionally pass symbols, e.g. USTEC):
    uv run --no-project --with pandas python scripts/test_ma_open_bias.py
"""
import math
import sys
from itertools import combinations

import numpy as np
import pandas as pd

from validate_gap_range_atr import ATR_N, BAR_MIN, CFG, load

MAS = [20, 50, 100, 200]
HORIZONS = {"1h": 60, "2h": 120, "3h": 180, "close": None}
POINT = 0.01


def sessions(sym):
    tz, o, c = CFG[sym]
    df = load(sym, tz)
    for n in MAS:
        df[f"sma{n}"] = df.close.rolling(n).mean()
    o_t, c_t = pd.Timestamp(o).time(), pd.Timestamp(c).time()
    expected = int((pd.Timestamp(c) - pd.Timestamp(o)).total_seconds() / 60 / BAR_MIN)
    last_slot = (pd.Timestamp(c) - pd.Timedelta(minutes=BAR_MIN)).time()
    t = df.index.time
    in_sess = (t >= o_t) & (t < c_t)
    pos = pd.Series(np.arange(len(df)), index=df.index)
    rows = []
    for day, s in df[in_sess].groupby(df[in_sess].index.date):
        if not (s.index[0].time() == o_t and s.index[-1].time() == last_slot and len(s) >= 0.95 * expected):
            continue
        i0 = pos[s.index[0]]
        pre = df.iloc[i0 - 1]
        # the pre-open bar must be the 5 minutes just before the open, with all SMAs defined
        if s.index[0] - df.index[i0 - 1] != pd.Timedelta(minutes=BAR_MIN) or pre[[f"sma{n}" for n in MAS]].isna().any():
            continue
        entry = s.open.iloc[0]
        row = {"day": pd.Timestamp(day), "range": s.high.max() - s.low.min(),
               "cost": s.spread.iloc[0] * POINT, "px": pre.close}
        for n in MAS:
            row[f"sma{n}"] = pre[f"sma{n}"]
        open_ts = s.index[0]
        for h, mins in HORIZONS.items():
            if mins is None:
                row[h] = s.close.iloc[-1] - entry
            else:
                ts = open_ts + pd.Timedelta(minutes=mins)
                row[h] = s.open[ts] - entry if ts in s.index else np.nan
        rows.append(row)
    d = pd.DataFrame(rows).set_index("day")
    d["atr"] = d["range"].rolling(ATR_N).mean().shift(1)
    d = d.dropna(subset=["atr"] + list(HORIZONS))
    for n in MAS:
        d[f"above{n}"] = d.px > d[f"sma{n}"]
    d["n_above"] = sum(d[f"above{n}"].astype(int) for n in MAS)
    s20, s50, s100, s200 = (d[f"sma{n}"] for n in MAS)
    d["stk"] = np.where((d.px > s20) & (s20 > s50) & (s50 > s100) & (s100 > s200), "bull",
                          np.where((d.px < s20) & (s20 < s50) & (s50 < s100) & (s100 < s200), "bear", "mixed"))
    for a, b in combinations(MAS, 2):
        d[f"{a}>{b}"] = d[f"sma{a}"] > d[f"sma{b}"]
    for h in HORIZONS:
        d[f"r_{h}"] = d[h] / d.atr  # gross long return in ATR
        d[f"c_{h}"] = d.cost / d.atr
    return d


def tstat(x):
    x = np.asarray(x, float)
    if len(x) < 3 or x.std(ddof=1) == 0:
        return np.nan
    return x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))


def pval(t):
    return math.erfc(abs(t) / math.sqrt(2)) if np.isfinite(t) else np.nan


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return (a.mean() - b.mean()) / se


def cell(g, h):
    """long side: net win %, mean net return in ATR. Short side is the mirror."""
    r, c = g[f"r_{h}"], g[f"c_{h}"]
    lw = 100 * ((r - c) > 0).mean()
    sw = 100 * ((-r - c) > 0).mean()
    return f"{lw:3.0f}/{sw:3.0f}% {100 * r.mean():+6.1f}"


def follow(d, sig, h):
    """sig: +1 long, -1 short, 0 flat. Net returns in ATR on days with a position."""
    m = sig != 0
    return (sig[m] * d.loc[m, f"r_{h}"] - d.loc[m, f"c_{h}"])


def report(sym):
    d = sessions(sym)
    n = len(d)
    half = d.index[n // 2]
    print(f"\n=== {sym}: {n} sessions {d.index[0].date()} .. {d.index[-1].date()} "
          f"(median spread {d.cost.median():.2f} pts = {100 * (d.cost / d.atr).median():.1f}% ATR) ===")
    print("cells: long win% / short win% (net of spread), mean gross long return in % of ATR")
    hdr = f"{'':22s} {'n':>4s} " + " ".join(f"{h:>17s}" for h in HORIZONS)
    print(hdr)
    print(f"{'all days':22s} {n:4d} " + " ".join(f"{cell(d, h):>17s}" for h in HORIZONS))

    def block(title, groups):
        print(f"-- {title}")
        for name, g in groups:
            print(f"{name:22s} {len(g):4d} " + " ".join(f"{cell(g, h):>17s}" for h in HORIZONS))

    for k in MAS:
        block(f"price vs SMA{k}", [(f"above SMA{k}", d[d[f'above{k}']]), (f"below SMA{k}", d[~d[f'above{k}']])])
    block("number of SMAs price is above", [(f"{k} of 4", g) for k, g in d.groupby("n_above")])
    block("SMA stack", [(k, d[d.stk == k]) for k in ["bull", "mixed", "bear"]])

    # Follow-the-signal tests: long when bullish, short when bearish
    sigs = {f"px>SMA{k}": np.where(d[f"above{k}"], 1, -1) for k in MAS}
    sigs.update({f"SMA{a}>SMA{b}": np.where(d[f"{a}>{b}"], 1, -1) for a, b in combinations(MAS, 2)})
    sigs["majority (>=3 / <=1)"] = np.select([d.n_above >= 3, d.n_above <= 1], [1, -1], 0)
    sigs["all 4 agree"] = np.select([d.n_above == 4, d.n_above == 0], [1, -1], 0)
    sigs["full stack"] = np.select([d.stk == "bull", d.stk == "bear"], [1, -1], 0)
    print("\nFollow the signal (long if bullish, short if bearish), net of spread, mean in % ATR")
    print(f"{'signal':22s} " + " ".join(f"{h:>30s}" for h in HORIZONS))
    print(f"{'':22s} " + " ".join(f"{'n  win%   mean    t  H1/H2':>30s}" for _ in HORIZONS))
    out = []
    for name, sig in sigs.items():
        sig = pd.Series(sig, index=d.index)
        cells = []
        for h in HORIZONS:
            x = follow(d, sig, h)
            h1, h2 = x[x.index < half], x[x.index >= half]
            t = tstat(x)
            cells.append(f"{len(x):3d} {100 * (x > 0).mean():4.0f} {100 * x.mean():+6.1f} {t:+5.1f} "
                         f"{100 * h1.mean():+4.0f}/{100 * h2.mean():+4.0f}")
            out.append({"sym": sym, "signal": name, "h": h, "n": len(x), "win": (x > 0).mean(),
                        "mean": x.mean(), "t": t, "p": pval(t), "h1": h1.mean(), "h2": h2.mean()})
        print(f"{name:22s} " + " ".join(f"{c:>30s}" for c in cells))
    return d, pd.DataFrame(out)


def pooled(ds):
    """All symbols stacked (US30 and USTEC are highly correlated, so this overstates n)."""
    d = pd.concat(ds)
    print(f"\n=== pooled, {len(d)} symbol-days (US30/USTEC overlap, so effective n is smaller) ===")
    print(f"{'above vs below':14s} " + " ".join(f"{h:>22s}" for h in HORIZONS))
    for k in MAS:
        cells = []
        for h in HORIZONS:
            a, b = d.loc[d[f"above{k}"], f"r_{h}"], d.loc[~d[f"above{k}"], f"r_{h}"]
            t = welch(a, b)
            cells.append(f"{100 * a.mean():+5.1f} vs {100 * b.mean():+5.1f} t{t:+4.1f}")
        print(f"{'SMA' + str(k):14s} " + " ".join(f"{c:>22s}" for c in cells))


if __name__ == "__main__":
    syms = sys.argv[1:] or list(CFG)
    ds, outs = [], []
    for sym in syms:
        d, o = report(sym)
        ds.append(d)
        outs.append(o)
    if len(ds) > 1:
        pooled(ds)
    o = pd.concat(outs)
    print(f"\n{len(o)} follow-the-signal tests in total; best |t| values (expect ~{0.05 * len(o):.0f} "
          f"with p<0.05 by chance alone):")
    o["abs_t"] = o.t.abs()
    best = o.sort_values("abs_t", ascending=False).head(12)
    for _, r in best.iterrows():
        print(f"  {r.sym:6s} {r.signal:22s} {r.h:6s} n={r.n:3d} win {100 * r.win:3.0f}%  "
              f"mean {100 * r['mean']:+5.1f}% ATR  t {r.t:+4.1f}  p {r.p:.3f}  halves {100 * r.h1:+4.0f}/{100 * r.h2:+4.0f}")
    print(f"tests with p<0.05: {(o.p < 0.05).sum()} of {len(o)}")
