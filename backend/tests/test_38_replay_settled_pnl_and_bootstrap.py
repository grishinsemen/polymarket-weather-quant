"""Tests for Point 6: Settled-Only vs Open uPnL separation and daily Block-Bootstrap 95% CI."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from weather_quant.domain.models import PositionRecord
from weather_quant.replay.metrics import (
    compute_daily_block_bootstrap_ci,
    compute_strategy_contour_metrics,
)


def test_daily_block_bootstrap_ci_deterministic_and_bounds() -> None:
    # Too few days -> None
    assert compute_daily_block_bootstrap_ci([1.0, 2.0]) == (None, None, None)

    # Strictly positive days -> 95% CI strictly positive, P(>0) == 1.0
    lo, hi, p_pos = compute_daily_block_bootstrap_ci([2.0, 3.0, 1.5, 4.0, 2.5])
    assert lo is not None and hi is not None and p_pos is not None
    assert lo > 0.0
    assert hi >= lo
    assert p_pos == pytest.approx(1.0)

    # Deterministic across calls with same seed
    assert compute_daily_block_bootstrap_ci([2.0, -1.0, 3.0, -0.5, 1.5]) == compute_daily_block_bootstrap_ci(
        [2.0, -1.0, 3.0, -0.5, 1.5]
    )


def test_strategy_contour_metrics_separates_settled_and_open_pnl() -> None:
    t0 = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
    positions = [
        PositionRecord(
            position_id="p1",
            event_id="e1",
            station_icao="RKSI",
            bucket_id="b1",
            bucket_label="5°C",
            outcome_side="NO",
            shares=0.0,
            avg_entry_price=0.65,
            cost_basis_usd=0.0,
            mark_price=1.0,
            unrealized_pnl_usd=0.0,
            realized_pnl_usd=2.50,
            status="SETTLED",
            model_version="m1",
            strategy_version="s1",
            updated_at_utc=t0,
        ),
        PositionRecord(
            position_id="p2",
            event_id="e2",
            station_icao="EDDM",
            bucket_id="b2",
            bucket_label="2°C",
            outcome_side="NO",
            shares=0.0,
            avg_entry_price=0.60,
            cost_basis_usd=0.0,
            mark_price=0.80,
            unrealized_pnl_usd=0.0,
            realized_pnl_usd=1.20,
            status="CLOSED",
            model_version="m1",
            strategy_version="s1",
            updated_at_utc=t0 + timedelta(days=1),
        ),
        PositionRecord(
            position_id="p3",
            event_id="e3",
            station_icao="KLGA",
            bucket_id="b3",
            bucket_label="40°F",
            outcome_side="NO",
            shares=7.35,
            avg_entry_price=0.68,
            cost_basis_usd=5.0,
            mark_price=0.50,
            unrealized_pnl_usd=-1.32,
            realized_pnl_usd=0.0,
            status="OPEN",
            model_version="m1",
            strategy_version="s1",
            updated_at_utc=t0 + timedelta(days=2),
        ),
    ]
    equity_points = [
        (t0, 102.5),
        (t0 + timedelta(days=1), 103.7),
        (t0 + timedelta(days=2), 102.38),
        (t0 + timedelta(days=3), 104.10),
    ]
    metrics = compute_strategy_contour_metrics(
        fills=[],
        clvs=[],
        positions=positions,
        equity_points=equity_points,
        initial_bankroll=100.0,
        final_equity=104.10,
        net_return_pct=4.10,
        max_drawdown_usd=1.32,
    )
    assert metrics.settled_pnl_usd == pytest.approx(3.70)
    assert metrics.open_unrealized_pnl_usd == pytest.approx(-1.32)
    assert metrics.settled_position_count == 2
    assert metrics.open_position_count == 1
    assert metrics.bootstrap_pnl_ci95_low is not None
    assert metrics.bootstrap_pnl_ci95_high is not None
    assert metrics.bootstrap_prob_positive is not None
    assert metrics.bootstrap_prob_positive > 0.5
