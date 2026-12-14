"""Screen the to_check.md proxies: does anything known early in the day predict a trend day?

Outcome: efficiency ratio (|net move| / distance travelled on M5 closes) of the rest of the cash
session after the first 30 minutes. Trend day = highest third of all days, choppy day = lowest third.
Every feature uses only information available 30 minutes after the cash open.

Two extra checks:
- chance benchmark: the same efficiency ratio after flipping the sign of each M5 move at random,
  which keeps each day's volatility but removes any tendency to trend or revert;
- second outcome: size of the net move of the rest of the session in ATR units.

Usage (optionally pass symbols, e.g. USTEC):
    uv run --no-project --with pandas python scripts/screen_trend_day_predictors.py
"""
import sys

import numpy as np
import pandas as pd

from validate_gap_range_atr import ATR_N, BAR_MIN, CFG, OR_MIN, block_bootstrap_ci, load, partial_spearman

FEATURES = {
    "gap": "overnight gap size / ATR",
    "overnight": "overnight range / ATR",
    "on_dir": "overnight directionality (gap / overnight range)",
    "opening": "first 30 min range / ATR",
    "or_dir": "first 30 min directionality (net / range)",
    "prev": "prior day range / ATR",
    "prev_er": "prior day efficiency ratio",
    "outside_prev": "distance outside prior day's range / ATR",
    "donch20": "distance from middle of 20-day range",
    "sma20": "distance from 20-day average / ATR",
    "d_er10": "daily efficiency ratio, 10 days",
    "adx14": "daily ADX(14)",
    "vol_regime": "ATR(14) / 60-day average range",
}


NULL_DRAWS = 200


def wilder(s, n):
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def daily(sym):
    tz, o, c = CFG[sym]
    df = load(sym, tz)
    o_t, c_t = pd.Timestamp(o).time(), pd.Timestamp(c).time()
    expected = int((pd.Timestamp(c) - pd.Timestamp(o)).total_seconds() / 60 / BAR_MIN)
    last_slot = (pd.Timestamp(c) - pd.Timedelta(minutes=BAR_MIN)).time()
    k = OR_MIN // BAR_MIN
    t = df.index.time
    sess = df[(t >= o_t) & (t < c_t)]
    rows, prev_close_ts = [], None
    rng_null = np.random.default_rng(0)
    for day, s in sess.groupby(sess.index.date):
        if not (s.index[0].time() == o_t and s.index[-1].time() == last_slot and len(s) >= 0.95 * expected):
            prev_close_ts = None
            continue
        rest = s.iloc[k:]
        p30 = rest.open.iloc[0]
        closes = rest.close.values
        moves = np.diff(np.concatenate([[p30], closes]))
        path = np.abs(moves).sum()
        signs = rng_null.choice([-1.0, 1.0], size=(NULL_DRAWS, len(moves)))
        er_null = np.abs((signs * np.abs(moves)).sum(axis=1)) / path
        full_path = np.abs(np.diff(np.concatenate([[s.open.iloc[0]], s.close.values]))).sum()
        on = np.nan
        if prev_close_ts is not None:
            x = df[(df.index > prev_close_ts) & (df.index < s.index[0])]
            if len(x) >= 60:
                on = x.high.max() - x.low.min()
        prev_close_ts = s.index[-1]
        rows.append({
            "day": pd.Timestamp(day), "O": s.open.iloc[0], "H": s.high.max(), "L": s.low.min(),
            "C": s.close.iloc[-1], "p30": p30, "on": on,
            "or": s.high.iloc[:k].max() - s.low.iloc[:k].min(),
            "er_rest": abs(closes[-1] - p30) / path,
            "er_null": er_null,
            "net_rest": abs(closes[-1] - p30),
            "er_full": abs(s.close.iloc[-1] - s.open.iloc[0]) / full_path,
        })
    d = pd.DataFrame(rows).set_index("day")
    rng = d.H - d.L
    pc, ph, pl = d.C.shift(1), d.H.shift(1), d.L.shift(1)
    d["atr"] = rng.rolling(ATR_N).mean().shift(1)
    gap = (d.O - pc).abs()
    d["net_atr"] = d.net_rest / d.atr
    d["gap"] = gap / d.atr
    d["overnight"] = d.on / d.atr
    d["on_dir"] = gap / d.on
    d["opening"] = d["or"] / d.atr
    d["or_dir"] = (d.p30 - d.O).abs() / d["or"]
    d["prev"] = rng.shift(1) / d.atr
    d["prev_er"] = d.er_full.shift(1)
    d["outside_prev"] = np.maximum(0, np.maximum(d.p30 - ph, pl - d.p30)) / d.atr
    hi20, lo20 = d.H.rolling(20).max().shift(1), d.L.rolling(20).min().shift(1)
    d["donch20"] = ((d.p30 - lo20) / (hi20 - lo20) - 0.5).abs() * 2
    d["sma20"] = (d.p30 - d.C.rolling(20).mean().shift(1)).abs() / d.atr
    d["d_er10"] = ((d.C - d.C.shift(10)).abs() / d.C.diff().abs().rolling(10).sum()).shift(1)
    tr = pd.concat([rng, (d.H - pc).abs(), (d.L - pc).abs()], axis=1).max(axis=1)
    up, dn = d.H - ph, pl - d.L
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index)
    atr_w = wilder(tr, 14)
    pdi, mdi = 100 * wilder(pdm, 14) / atr_w, 100 * wilder(mdm, 14) / atr_w
    d["adx14"] = wilder(100 * (pdi - mdi).abs() / (pdi + mdi), 14).shift(1)
    d["vol_regime"] = d.atr / rng.rolling(60).mean().shift(1)
    days = d.index.to_series().diff().dt.days
    return d[(days == 1) | ((days == 3) & (d.index.day_of_week == 0))]


def report(sym):
    d = daily(sym)
    lo, hi = d.er_rest.quantile([1 / 3, 2 / 3])
    print(f"\n=== {sym}: {len(d)} sessions {d.index[0].date()} .. {d.index[-1].date()} ===")
    null = np.concatenate(d.er_null.values)
    qs = [1 / 3, 0.5, 2 / 3, 0.9]
    print("efficiency ratio percentiles (33/50/67/90):  observed "
          + " ".join(f"{v:.3f}" for v in d.er_rest.quantile(qs))
          + "   chance " + " ".join(f"{v:.3f}" for v in np.quantile(null, qs)))
    print(f"observed days above the chance 67th percentile: {100 * (d.er_rest > np.quantile(null, 2 / 3)).mean():.0f}% "
          f"(chance 33%);  above the chance 90th: {100 * (d.er_rest > np.quantile(null, 0.9)).mean():.0f}% (chance 10%)")
    print(f"{'feature':50s} {'n':>4s} {'rho':>6s} {'95% CI':>16s} {'halves':>13s}   "
          f"{'% trend days low/mid/high third':>32s}   {'% choppy low/mid/high':>22s}")
    out = {}
    for f, label in FEATURES.items():
        x = d.dropna(subset=[f])
        n, half = len(x), len(x) // 2
        a, y = x[f].values, x.er_rest.values
        rho = partial_spearman(a, y, [])
        ci = block_bootstrap_ci(lambda i: partial_spearman(a[i], y[i], []), n)
        h1, h2 = partial_spearman(a[:half], y[:half], []), partial_spearman(a[half:], y[half:], [])
        if (x[f] == 0).mean() > 0.3:
            groups = [x[x[f] == 0], x.iloc[0:0], x[x[f] > 0]]
        else:
            b = pd.qcut(x[f].rank(method="first"), 3, labels=False)
            groups = [x[b == i] for i in range(3)]
        tr = "/".join(f"{100 * (g.er_rest > hi).mean():3.0f}" if len(g) else "  -" for g in groups)
        ch = "/".join(f"{100 * (g.er_rest < lo).mean():3.0f}" if len(g) else "  -" for g in groups)
        print(f"{label:50s} {n:4d} {rho:6.2f}   [{ci[0]:5.2f}, {ci[1]:5.2f}] {h1:6.2f}/{h2:5.2f}   {tr:>32s}   {ch:>22s}")
        xn = x.dropna(subset=["atr"])
        an, yn, atr = xn[f].values, xn.net_atr.values, xn.atr.values
        rho_net = partial_spearman(an, yn, [atr])
        ci_net = block_bootstrap_ci(lambda i: partial_spearman(an[i], yn[i], [atr[i]]), len(xn))
        out[f] = (rho, ci[0], ci[1], h1, h2, rho_net, ci_net[0], ci_net[1])
    return out


if __name__ == "__main__":
    syms = sys.argv[1:] or list(CFG)
    res = {s: report(s) for s in syms}
    print("\n=== summary: rho per symbol; * = 95% CI excludes zero ===")
    for f, label in FEATURES.items():
        cells = " ".join(
            f"{res[s][f][0]:6.2f}{'*' if res[s][f][1] > 0 or res[s][f][2] < 0 else ' '}" for s in syms
        )
        same_sign = len({np.sign(res[s][f][0]) for s in syms} | {np.sign(v) for s in syms for v in res[s][f][3:5]}) == 1
        print(f"{label:50s} {cells}   {'same sign everywhere, both halves' if same_sign else ''}")
    print("\n=== second outcome: size of the net move of the rest of the session / ATR (ATR level controlled) ===")
    for f, label in FEATURES.items():
        cells = " ".join(
            f"{res[s][f][5]:6.2f}{'*' if res[s][f][6] > 0 or res[s][f][7] < 0 else ' '}" for s in syms
        )
        print(f"{label:50s} {cells}")
