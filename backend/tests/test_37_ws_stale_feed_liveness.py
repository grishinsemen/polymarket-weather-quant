"""Tests for Point 5: WS STALE_FEED liveness separation (quiet subscribed books stay fresh on live WS)."""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone

import pytest

from weather_quant.clob.orderbook_ws import ClobOrderBookStream
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import Bucket, Polarity, Station, WeatherEvent


def _make_event() -> WeatherEvent:
    station = Station(
        icao="EDDM",
        name="Munich Airport",
        city="Munich",
        country="DE",
        lat=48.3538,
        lon=11.7861,
        elevation_m=453.0,
        timezone="Europe/Berlin",
    )
    return WeatherEvent(
        event_id="evt-eddm-ws-liveness",
        slug="lowest-temperature-in-munich-on-december-14",
        title="Lowest temperature in Munich on December 14?",
        url="https://polymarket.com/event/lowest-temperature-in-munich-on-december-14",
        station=station,
        local_date=date(2026, 12, 14),
        polarity=Polarity.LOWEST,
        remark_tenths_enabled=False,
        unit="C",
        buckets=[
            Bucket(
                bucket_id="b-quiet",
                market_id="m-quiet",
                token_id="tok-quiet",
                label="-2°C",
                lower_bound=-2.0,
                upper_bound=-2.0,
                outcome_index=0,
            ),
            Bucket(
                bucket_id="b-active",
                market_id="m-active",
                token_id="tok-active",
                label="-1°C",
                lower_bound=-1.0,
                upper_bound=-1.0,
                outcome_index=1,
            ),
        ],
        fees_enabled=True,
        fee_type="weather_fees",
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc),
    )


class _ControlledWs:
    """Async queue-driven WebSocket stub for deterministic WS liveness testing."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.sent: list[str] = []

    async def send(self, message: str) -> None:
        self.sent.append(message)

    async def recv(self) -> str:
        item = await self.queue.get()
        if item is None:
            raise EOFError("closed")
        return item

    async def close(self) -> None:
        pass


@pytest.mark.asyncio
async def test_quiet_subscribed_bucket_stays_fresh_while_ws_alive_and_turns_stale_on_disconnect() -> None:
    t0 = datetime(2026, 12, 13, 18, 0, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    event = _make_event()
    ws = _ControlledWs()

    async def ws_factory(_url: str) -> _ControlledWs:
        return ws

    stream = ClobOrderBookStream(
        ws_factory=ws_factory,
        clock=clock,
        stale_threshold_seconds=30.0,
        max_quiet_book_age_seconds=300.0,
        ping_interval_seconds=60.0,
    )
    stream.register_event(event)

    session_task = asyncio.create_task(stream.run_forever(max_sessions=1))
    await asyncio.sleep(0.02)

    # Initial book snapshots for both tokens at t=0
    await ws.queue.put(
        json.dumps(
            {
                "event_type": "book",
                "asset_id": "tok-quiet",
                "bids": [{"price": "0.30", "size": "50"}],
                "asks": [{"price": "0.34", "size": "50"}],
            }
        )
    )
    await ws.queue.put(
        json.dumps(
            {
                "event_type": "book",
                "asset_id": "tok-active",
                "bids": [{"price": "0.45", "size": "50"}],
                "asks": [{"price": "0.49", "size": "50"}],
            }
        )
    )
    await asyncio.sleep(0.02)
    assert stream.is_stale("tok-quiet") is False
    assert stream.is_stale("tok-active") is False

    # Advance 45s (>30s threshold): only a PONG arrives on the live WS; tok-quiet had NO price delta
    clock.advance(timedelta(seconds=45))
    await ws.queue.put("PONG")
    await asyncio.sleep(0.02)

    # Quiet subscribed bucket MUST remain fresh, with ingested_at_utc updated to live heartbeat
    assert stream.is_stale("tok-quiet") is False
    snap_quiet = stream.get_snapshot("tok-quiet")
    assert snap_quiet is not None
    assert snap_quiet.is_stale is False
    assert (clock.now() - snap_quiet.ingested_at_utc).total_seconds() <= 1.0
    assert stream.summarize_event(event).has_stale_feed is False

    # Advance another 31s WITHOUT any WS message -> both turn stale immediately
    clock.advance(timedelta(seconds=31))
    assert stream.is_stale("tok-quiet") is True
    assert stream.is_stale("tok-active") is True

    # Sibling delta arrives at t=76s -> live WS restores freshness for quiet sibling too
    await ws.queue.put(
        json.dumps(
            {
                "event_type": "price_change",
                "price_changes": [{"asset_id": "tok-active", "price": "0.46", "size": "60", "side": "BUY"}],
            }
        )
    )
    await asyncio.sleep(0.02)
    assert stream.is_stale("tok-quiet") is False
    assert stream.is_stale("tok-active") is False

    # Advance past max_quiet_book_age_seconds (300s) even with fresh PONG -> forces periodic REST resync
    clock.advance(timedelta(seconds=240))
    await ws.queue.put("PONG")
    await asyncio.sleep(0.02)
    assert stream.is_stale("tok-quiet") is True
    assert stream.is_stale("tok-active") is False  # active was updated at t=76s (240s <= 300s)

    # Disconnect WS -> without live WS, strict per-token book_age (240s > 30s) marks tok-active stale immediately
    await ws.queue.put(None)
    await session_task
    assert stream._ws_connected is False
    assert stream.is_stale("tok-active") is True
    assert stream.is_stale("tok-quiet") is True
