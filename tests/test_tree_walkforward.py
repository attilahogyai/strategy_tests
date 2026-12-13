import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tree_walkforward as tw

POINT = 0.01


def make_bars(weeks=12, seed=0, drift=0.0):
    """M5 bars, Mon-Fri 01:00-23:55, with an optional upward drift between 15:00 and 17:00."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-06", periods=5 * weeks)
    time = pd.DatetimeIndex([day + pd.Timedelta(minutes=5 * k) for day in days for k in range(12, 288)])
    step = rng.normal(0, 2, len(time)) + np.where((time.hour >= 15) & (time.hour < 17), drift, 0.0)
    close = 20000 + np.cumsum(step)
    open_ = close - step
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + rng.uniform(0, 1, len(time)),
            "low": np.minimum(open_, close) - rng.uniform(0, 1, len(time)),
            "close": close,
            "tick_volume": rng.integers(50, 500, len(time)),
            "spread": 100,
        },
        index=time.rename("time"),
    )


def test_features_do_not_look_ahead():
    bars = make_bars(weeks=2)
    cut = len(bars) - 300
    full = tw.build_features(bars).iloc[:cut]
    truncated = tw.build_features(bars.iloc[:cut])
    pd.testing.assert_frame_equal(full, truncated)


def test_labels_charge_spread_and_skip_gaps():
    bars = make_bars(weeks=1)
    hold = 3
    labels = tw.build_labels(bars, hold, POINT, extra_cost=0.5)
    gross = bars["close"].iloc[103] - bars["open"].iloc[101]

    assert labels["long"].iloc[100] == pytest.approx(gross - 1.0 - 0.5)
    assert labels["short"].iloc[100] == pytest.approx(-gross - 1.0 - 0.5)

    last_bar_of_day = 275
    assert labels.iloc[last_bar_of_day - hold].notna().all()
    assert labels.iloc[last_bar_of_day - hold + 1 : last_bar_of_day + 1].isna().all().all()


def test_simulate_holds_one_position_and_skips_untradeable_bars():
    leaf = np.array([1, 1, -1, 1, 2, 1, 1])
    signal = np.array([0, 1, -1])
    long = np.arange(7, dtype=float)
    short = -long
    assert tw.simulate(leaf, signal, long, short, spacing=3) == [(0, 1, 0.0), (3, 1, 3.0), (6, 1, 6.0)]
    assert [bar for bar, _, _ in tw.simulate(leaf, signal, long, short, spacing=1)] == [0, 1, 3, 4, 5, 6]


def test_purge_losers_switches_off_only_losing_leaves():
    signal = np.array([0, 1, -1, 1])
    out = tw.purge_losers(signal, np.array([1, 1, 2, 2]), np.array([5.0, -8.0, -1.0, 4.0]))
    assert out.tolist() == [0, 0, -1, 1]


@pytest.mark.parametrize("mode", tw.MODES)
def test_walk_forward_trades_a_planted_edge_out_of_sample(mode):
    cfg = tw.Config(mode=mode, train_weeks=4, val_weeks=1, min_leaf=100)
    ds = tw.prepare(make_bars(weeks=12, drift=1.5), POINT, cfg)
    result = tw.walk_forward(ds, cfg)
    stats = tw.summarize(result)

    assert stats["weeks"] == 8
    assert stats["total_pts"] > 0
    assert stats["total_pts"] > tw.permutation_totals(result, runs=20).max()
    assert (result.trades["entry_time"] >= pd.Timestamp(result.weeks[0])).all()


def test_fixed_side_filter_drops_losing_leaves_of_the_every_bar_strategy():
    cfg = tw.Config(train_weeks=4, min_leaf=100, side="long", every_bar=True)
    ds = tw.prepare(make_bars(weeks=12, drift=1.5), POINT, cfg)
    result = tw.walk_forward(ds, cfg)
    stats = tw.summarize(result)

    tested = np.isin(ds.week, result.weeks) & ds.valid
    assert stats["unfiltered_trades"] == tested.sum()
    assert stats["unfiltered_avg_pts"] == pytest.approx(ds.long[tested].mean())
    assert (result.trades["side"] == 1).all()
    assert 0 < stats["trades"] < stats["unfiltered_trades"]
    assert stats["avg_pts"] > stats["unfiltered_avg_pts"]
