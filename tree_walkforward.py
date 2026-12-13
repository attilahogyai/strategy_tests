"""Walk-forward decision-tree strategy test on bar data.

Each week a depth-limited regression tree is grown on the trailing `train_weeks`
weeks and its leaves are traded during the following week. A bar that falls in
an active leaf opens a position at the next bar's open and closes it `hold` bars
later. No position is held across a session break or a gap in the data.

The base strategy is set by `side` and `every_bar`. With side "long" or "short"
and every_bar on, it opens that trade on every bar and the tree only filters:
leaves where the base trade lost over the training weeks are dropped. With side
"best" each leaf trades whichever direction did better in training. With
every_bar off only one position is open at a time.

Leaf selection modes:
  insample    regrow weekly, trade leaves with positive in-sample expectancy
  validation  grow on the first weeks of the window, keep only leaves that are
              also profitable on the last `val_weeks` weeks of it
  purge       keep a tree for up to `tree_life` weeks and switch off every leaf
              that lost money in the week just traded

Prices are BID: a long pays the spread on entry, a short pays it on exit.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

DATA_DIR = Path(__file__).resolve().parent / "data"
MODES = ("insample", "validation", "purge")
SIDES = {"long": 1, "short": -1, "best": 0}
ATR_BARS = 14


@dataclass(frozen=True)
class Config:
    mode: str = "insample"
    train_weeks: int = 8
    val_weeks: int = 2
    depth: int = 4
    min_leaf: int = 300
    hold: int = 12
    min_edge: float = 0.0
    extra_cost: float = 0.0
    tree_life: int = 4
    min_val_samples: int = 50
    side: str = "best"
    every_bar: bool = False


@dataclass(frozen=True)
class Dataset:
    time: np.ndarray
    week: np.ndarray
    features: list[str]
    X: np.ndarray
    target: np.ndarray
    long: np.ndarray
    short: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class Result:
    trades: pd.DataFrame
    weeks: np.ndarray
    replays: list[tuple]
    importance: pd.Series
    spacing: int
    unfiltered_total: float
    unfiltered_trades: int


def load_bars(symbol: str, timeframe: str = "M5", data_dir: Path = DATA_DIR) -> pd.DataFrame:
    files = sorted((Path(data_dir) / symbol / timeframe).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files in {Path(data_dir) / symbol / timeframe}")
    bars = pd.concat((pd.read_csv(f, parse_dates=["time"]) for f in files), ignore_index=True)
    return bars.drop_duplicates("time", keep="last").sort_values("time").set_index("time")


def load_point(symbol: str, data_dir: Path = DATA_DIR) -> float:
    return float(json.loads((Path(data_dir) / symbol / "instrument.json").read_text())["point"])


def average_true_range(bars: pd.DataFrame, n: int = ATR_BARS) -> pd.Series:
    prev_close = bars["close"].shift(1)
    true_range = pd.concat(
        [bars["high"] - bars["low"], (bars["high"] - prev_close).abs(), (bars["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(n).mean()


def build_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Features known at the close of each bar. Nothing here may look ahead."""
    o, h, l, c = bars["open"], bars["high"], bars["low"], bars["close"]
    atr = average_true_range(bars)
    f = pd.DataFrame(index=bars.index)

    for n in (1, 3, 6, 12, 24, 48):
        f[f"ret_{n}"] = (c - c.shift(n)) / atr
    for n in (20, 50, 200):
        f[f"ema_dist_{n}"] = (c - c.ewm(span=n, adjust=False).mean()) / atr

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi_14"] = (100 - 100 / (1 + gain / loss)).fillna(50)

    high_48, low_48 = h.rolling(48).max(), l.rolling(48).min()
    f["range_pos_48"] = ((c - low_48) / (high_48 - low_48)).where(high_48 > low_48, 0.5)
    f["atr_ratio"] = atr / atr.rolling(200).mean()
    f["bar_range"] = (h - l) / atr
    f["bar_body"] = ((c - o) / (h - l)).where(h > l, 0.0)
    f["volume_ratio"] = bars["tick_volume"] / bars["tick_volume"].rolling(200).mean()

    session = bars.index.normalize()
    day_high, day_low = h.groupby(session).cummax(), l.groupby(session).cummin()
    f["from_day_open"] = (c - o.groupby(session).transform("first")) / atr
    f["day_range_pos"] = ((c - day_low) / (day_high - day_low)).where(day_high > day_low, 0.5)
    f["hour"] = bars.index.hour + bars.index.minute / 60
    f["weekday"] = bars.index.day_of_week

    f = f.replace([np.inf, -np.inf], np.nan)
    f[atr.isna() | f["atr_ratio"].isna()] = np.nan
    return f


def build_labels(bars: pd.DataFrame, hold: int, point: float, extra_cost: float = 0.0) -> pd.DataFrame:
    """Outcome of deciding at the close of bar i: enter at open[i+1], exit at close[i+hold]."""
    entry, exit_ = bars["open"].shift(-1), bars["close"].shift(-hold)
    spread = bars["spread"] * point
    gross = exit_ - entry
    bar_span = pd.Series(bars.index, index=bars.index).diff().median()
    exit_time = pd.Series(bars.index, index=bars.index).shift(-hold)
    contiguous = (exit_time - bars.index) == hold * bar_span

    labels = pd.DataFrame(
        {
            "target": gross / average_true_range(bars),
            "long": gross - spread.shift(-1) - extra_cost,
            "short": -gross - spread.shift(-hold) - extra_cost,
        }
    )
    labels[~contiguous.to_numpy()] = np.nan
    return labels


def prepare(bars: pd.DataFrame, point: float, cfg: Config) -> Dataset:
    features = build_features(bars)
    labels = build_labels(bars, cfg.hold, point, cfg.extra_cost)
    valid = features.notna().all(axis=1) & labels.notna().all(axis=1)
    return Dataset(
        time=bars.index.to_numpy(),
        week=bars.index.to_period("W-SUN").start_time.to_numpy(),
        features=list(features.columns),
        X=features.to_numpy(dtype=float),
        target=labels["target"].to_numpy(),
        long=labels["long"].to_numpy(),
        short=labels["short"].to_numpy(),
        valid=valid.to_numpy(),
    )


def leaf_means(leaf: np.ndarray, values: np.ndarray, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    count = np.bincount(leaf, minlength=n_nodes)
    total = np.bincount(leaf, weights=values, minlength=n_nodes)
    return np.divide(total, count, out=np.full(n_nodes, np.nan), where=count > 0), count


def leaf_signals(model, ds: Dataset, fit_idx: np.ndarray, val_idx: np.ndarray | None, cfg: Config) -> np.ndarray:
    """Per tree node: +1 trade long, -1 trade short, 0 stay out."""
    n_nodes = model.tree_.node_count
    leaf = model.apply(ds.X[fit_idx])
    long_edge, _ = leaf_means(leaf, ds.long[fit_idx], n_nodes)
    short_edge, _ = leaf_means(leaf, ds.short[fit_idx], n_nodes)
    side = np.where(long_edge >= short_edge, 1, -1)
    if SIDES[cfg.side]:
        side = np.full(n_nodes, SIDES[cfg.side])
    edge = np.where(side > 0, long_edge, short_edge)

    if val_idx is not None:
        edge = np.full(n_nodes, np.nan)
        if len(val_idx):
            leaf = model.apply(ds.X[val_idx])
            long_edge, count = leaf_means(leaf, ds.long[val_idx], n_nodes)
            short_edge, _ = leaf_means(leaf, ds.short[val_idx], n_nodes)
            edge = np.where(side > 0, long_edge, short_edge)
            edge[count < cfg.min_val_samples] = np.nan

    return np.where(edge > cfg.min_edge, side, 0)


def grow(ds: Dataset, train_weeks: np.ndarray, cfg: Config):
    fit_weeks, val_weeks = train_weeks, None
    if cfg.mode == "validation":
        fit_weeks, val_weeks = train_weeks[: -cfg.val_weeks], train_weeks[-cfg.val_weeks :]
    fit_idx = np.flatnonzero(np.isin(ds.week, fit_weeks) & ds.valid)
    if len(fit_idx) < 2 * cfg.min_leaf:
        return None, None
    val_idx = None if val_weeks is None else np.flatnonzero(np.isin(ds.week, val_weeks) & ds.valid)

    model = DecisionTreeRegressor(max_depth=cfg.depth, min_samples_leaf=cfg.min_leaf, random_state=0)
    model.fit(ds.X[fit_idx], ds.target[fit_idx])
    return model, leaf_signals(model, ds, fit_idx, val_idx, cfg)


def simulate(leaf: np.ndarray, signal: np.ndarray, long: np.ndarray, short: np.ndarray, spacing: int) -> list[tuple]:
    """Trades as (bar, side, pnl), at least `spacing` bars apart. `leaf` is -1 on bars that cannot be traded."""
    side = np.where(leaf >= 0, signal[leaf], 0)
    bars = np.flatnonzero(side)
    if spacing > 1:
        keep, free = [], 0
        for i in bars.tolist():
            if i >= free:
                keep.append(i)
                free = i + spacing
        bars = np.array(keep, dtype=int)
    pnl = np.where(side[bars] > 0, long[bars], short[bars])
    return list(zip(bars.tolist(), side[bars].tolist(), pnl.tolist()))


def purge_losers(signal: np.ndarray, traded_leaf: np.ndarray, pnl: np.ndarray) -> np.ndarray:
    """Switch off every leaf whose trades lost money in total."""
    realized = np.bincount(traded_leaf, weights=pnl, minlength=len(signal))
    return np.where(realized < 0, 0, signal)


def walk_forward(ds: Dataset, cfg: Config) -> Result:
    if cfg.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if cfg.mode == "validation" and not 0 < cfg.val_weeks < cfg.train_weeks:
        raise ValueError("val_weeks must be between 1 and train_weeks - 1")
    if cfg.side not in SIDES:
        raise ValueError(f"side must be one of {tuple(SIDES)}")

    spacing = 1 if cfg.every_bar else cfg.hold
    unfiltered = []
    weeks = np.unique(ds.week)
    rows, replays = [], []
    importance, trees = np.zeros(len(ds.features)), 0
    model = signal = None
    age = 0

    for k in range(cfg.train_weeks, len(weeks)):
        if cfg.mode != "purge" or model is None or age >= cfg.tree_life or not signal.any():
            model, signal = grow(ds, weeks[k - cfg.train_weeks : k], cfg)
            age = 0
            if model is not None:
                importance += model.feature_importances_
                trees += 1
        if model is None:
            continue

        test = np.flatnonzero(ds.week == weeks[k])
        ok = ds.valid[test]
        leaf = np.full(len(test), -1)
        if ok.any():
            leaf[ok] = model.apply(ds.X[test[ok]])
        long, short = ds.long[test], ds.short[test]
        trades = simulate(leaf, signal, long, short, spacing)
        if SIDES[cfg.side]:
            everything = np.full_like(signal, SIDES[cfg.side])
            unfiltered += [pnl for _, _, pnl in simulate(leaf, everything, long, short, spacing)]
        leaf_nodes = np.flatnonzero(model.tree_.children_left == -1)
        replays.append((leaf, signal, leaf_nodes, long, short))

        for i, side, pnl in trades:
            rows.append((weeks[k], ds.time[test[i] + 1], ds.time[test[i] + cfg.hold], int(side), int(leaf[i]), pnl))

        age += 1
        if cfg.mode == "purge" and trades:
            traded_leaf = np.array([leaf[i] for i, _, _ in trades])
            signal = purge_losers(signal, traded_leaf, np.array([pnl for _, _, pnl in trades]))

    columns = ["week", "entry_time", "exit_time", "side", "leaf", "pnl"]
    return Result(
        trades=pd.DataFrame(rows, columns=columns),
        weeks=weeks[cfg.train_weeks :],
        replays=replays,
        importance=pd.Series(importance / max(trees, 1), index=ds.features).sort_values(ascending=False),
        spacing=spacing,
        unfiltered_total=float(np.sum(unfiltered)),
        unfiltered_trades=len(unfiltered),
    )


def permutation_totals(result: Result, runs: int = 200, seed: int = 0) -> np.ndarray:
    """Total PnL when each tree's long/short/flat decisions are shuffled across its leaves."""
    rng = np.random.default_rng(seed)
    totals = np.zeros(runs)
    for r in range(runs):
        for leaf, signal, leaf_nodes, long, short in result.replays:
            shuffled = np.zeros_like(signal)
            shuffled[leaf_nodes] = rng.permutation(signal[leaf_nodes])
            totals[r] += sum(pnl for _, _, pnl in simulate(leaf, shuffled, long, short, result.spacing))
    return totals


def summarize(result: Result) -> dict:
    trades = result.trades
    pnl = trades["pnl"].to_numpy(dtype=float)
    weekly = trades.groupby("week")["pnl"].sum().reindex(result.weeks, fill_value=0.0).to_numpy()
    equity = np.cumsum(pnl)
    wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    stats = {
        "weeks": len(weekly),
        "trades": len(pnl),
        "long_share": float((trades["side"] > 0).mean()) if len(pnl) else np.nan,
        "total_pts": pnl.sum(),
        "avg_pts": pnl.mean() if len(pnl) else np.nan,
        "win_rate": float((pnl > 0).mean()) if len(pnl) else np.nan,
        "profit_factor": wins / losses if losses else np.nan,
        "max_dd_pts": float((np.maximum.accumulate(equity) - equity).max()) if len(pnl) else 0.0,
        "weeks_up": float((weekly > 0).mean()) if len(weekly) else np.nan,
        "weekly_sharpe": weekly.mean() / weekly.std(ddof=1) * np.sqrt(52) if weekly.std(ddof=1) > 0 else np.nan,
    }
    if result.unfiltered_trades:
        stats["unfiltered_trades"] = result.unfiltered_trades
        stats["unfiltered_avg_pts"] = result.unfiltered_total / result.unfiltered_trades
    return stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbol", default="USTEC")
    p.add_argument("--timeframe", default="M5")
    p.add_argument("--mode", default="all", choices=MODES + ("all",))
    p.add_argument("--train-weeks", type=int, default=Config.train_weeks)
    p.add_argument("--val-weeks", type=int, default=Config.val_weeks)
    p.add_argument("--depth", type=int, default=Config.depth)
    p.add_argument("--min-leaf", type=int, default=Config.min_leaf, help="minimum training bars per leaf")
    p.add_argument("--hold", type=int, default=Config.hold, help="bars a position is held")
    p.add_argument("--side", default=Config.side, choices=tuple(SIDES), help="base trade; best = better side per leaf")
    p.add_argument("--every-bar", action="store_true", help="open a trade on every signal bar, positions overlap")
    p.add_argument("--min-edge", type=float, default=Config.min_edge, help="required leaf expectancy, points")
    p.add_argument("--extra-cost", type=float, default=Config.extra_cost, help="extra cost per trade, points")
    p.add_argument("--tree-life", type=int, default=Config.tree_life, help="purge mode: weeks before regrowing")
    p.add_argument("--permutations", type=int, default=200, help="shuffled-leaf baseline runs, 0 to skip")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--out", type=Path, help="directory for per-mode trade CSVs")
    args = p.parse_args(argv)

    bars = load_bars(args.symbol, args.timeframe, args.data_dir)
    point = load_point(args.symbol, args.data_dir)
    print(f"{args.symbol} {args.timeframe}: {len(bars):,} bars, {bars.index[0]} -> {bars.index[-1]}")

    table = {}
    for mode in MODES if args.mode == "all" else (args.mode,):
        cfg = Config(
            mode=mode, train_weeks=args.train_weeks, val_weeks=args.val_weeks, depth=args.depth,
            min_leaf=args.min_leaf, hold=args.hold, min_edge=args.min_edge, extra_cost=args.extra_cost,
            tree_life=args.tree_life, side=args.side, every_bar=args.every_bar,
        )
        result = walk_forward(prepare(bars, point, cfg), cfg)
        stats = summarize(result)
        if args.permutations:
            totals = permutation_totals(result, args.permutations)
            stats["shuffled_mean_pts"] = totals.mean()
            stats["p_value"] = (1 + (totals >= stats["total_pts"]).sum()) / (1 + len(totals))
        table[mode] = stats
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            result.trades.to_csv(args.out / f"{args.symbol}_{args.timeframe}_{mode}_trades.csv", index=False)
        top = ", ".join(f"{name} {value:.2f}" for name, value in result.importance.head(5).items())
        print(f"{mode}: top features: {top}")

    print()
    print(pd.DataFrame(table).round(3).to_string())


if __name__ == "__main__":
    main()
