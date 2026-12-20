"""Zero-SQLite in-memory StrategyStore drop-in for fast deterministic Experiment Replays."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Literal

from weather_quant.domain.models import (
    ClvSnapshot,
    FillRecord,
    MakerOrder,
    ModelVersionRecord,
    PortfolioSummary,
    PositionRecord,
    SignalCard,
    StrategyVersionRecord,
)
from weather_quant.strategy.engine import (
    R_TRADE_EDGE_REALIZED,
    AuditEntry,
)

_EPS = 1e-9
_RESTING_STATUSES = ("OPEN", "PARTIAL")
_BUY_ENTRY_COUNT_STATUSES = ("OPEN", "PARTIALLY_FILLED", "PARTIAL")


def _ensure_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _iso_key(ts: datetime) -> str:
    return _ensure_utc(ts).isoformat()


class InMemoryReplayStore:
    """Async in-memory drop-in matching StrategyStore without aiosqlite thread overhead.

    Preserves rowid tie-breaking and exact floating-point accounting for bit-exact parity
    against SQLite-backed ``StrategyStore``.
    """

    def __init__(self, *, record_audit: bool = False) -> None:
        self.db: Any = None
        self.record_audit = bool(record_audit)

        self._ensured_models: set[str] = set()
        self._model_versions: dict[str, ModelVersionRecord] = {}
        self._strategy_versions: dict[str, StrategyVersionRecord] = {}
        self._paused: bool = False

        self._audit_log: list[AuditEntry] = []
        self._next_audit_id: int = 1

        self._signals: list[tuple[str, int, SignalCard]] = []
        self._next_signal_seq: int = 1

        self._orders: dict[str, tuple[str, int, MakerOrder]] = {}
        self._next_order_seq: int = 1
        self._resting_by_event: dict[str, dict[str, MakerOrder]] = {}

        self._fills_by_id: dict[str, tuple[str, int, FillRecord]] = {}
        self._next_fill_seq: int = 1
        self._fills_by_order: dict[str, float] = {}
        self._fills_by_event: dict[str, list[FillRecord]] = {}
        self._fills_by_event_bucket: dict[tuple[str, str], list[FillRecord]] = {}
        self._buy_fills_by_event_bucket: dict[tuple[str, str], list[FillRecord]] = {}
        self._fills_by_eb_outcome: dict[tuple[str, str, str], list[tuple[str, int, FillRecord]]] = {}
        self._buy_order_ids_by_event_mv_sv: dict[tuple[str, str, str], set[str]] = {}
        self._fills_dirty_eb: set[tuple[str, str]] = set()

        self._positions_by_id: dict[str, tuple[str, int, PositionRecord]] = {}
        self._next_pos_seq: int = 1
        self._open_positions_by_key: dict[tuple[str, str, str], PositionRecord] = {}
        self._open_positions_by_id: dict[str, PositionRecord] = {}

        self._clv_by_id: dict[str, tuple[str, int, ClvSnapshot]] = {}
        self._next_clv_seq: int = 1

    # ---- schema / versions ----------------------------------------------------------------
    async def ensure_schema(self) -> None:
        return None

    async def ensure_model_version(self, model_version: str, now: datetime) -> None:
        if model_version in self._ensured_models:
            return
        if model_version not in self._model_versions:
            self._model_versions[model_version] = ModelVersionRecord(
                model_version=model_version,
                model_type="external",
                description=f"Auto-registered Model Version {model_version}",
                feature_schema_hash="unknown",
                config_json={},
                is_active=False,
                created_at_utc=_ensure_utc(now),
            )
        self._ensured_models.add(model_version)

    async def register_model_version(self, mv: ModelVersionRecord) -> ModelVersionRecord:
        self._model_versions.setdefault(mv.model_version, mv)
        self._ensured_models.add(mv.model_version)
        return mv

    async def register_strategy_version(self, record: StrategyVersionRecord) -> StrategyVersionRecord:
        prior = self._strategy_versions.get(record.strategy_version)
        if prior is not None:
            left = prior.model_dump(exclude={"created_at_utc", "is_active"})
            right = record.model_dump(exclude={"created_at_utc", "is_active"})
            if isinstance(left.get("config_json"), dict):
                left["config_json"] = {k: v for k, v in left["config_json"].items() if k != "ui_hidden"}
            if isinstance(right.get("config_json"), dict):
                right["config_json"] = {k: v for k, v in right["config_json"].items() if k != "ui_hidden"}
            if left != right:
                raise ValueError(
                    f"Strategy Version {record.strategy_version!r} is immutable; "
                    "register changed rules under a new strategy_version identifier."
                )
            return prior
        self._strategy_versions[record.strategy_version] = record
        return record

    # ---- pause state ----------------------------------------------------------------------
    async def is_paused(self) -> bool:
        return self._paused

    async def set_paused(self, paused: bool, now: datetime) -> None:
        del now
        self._paused = bool(paused)

    # ---- audit ----------------------------------------------------------------------------
    async def add_audit(
        self,
        *,
        decision: str,
        reason_codes: list[str],
        model_version: str,
        strategy_version: str,
        now: datetime,
        event_id: str | None = None,
        bucket_id: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        if not self.record_audit:
            return
        aid = self._next_audit_id
        self._next_audit_id += 1
        self._audit_log.append(
            AuditEntry(
                audit_id=aid,
                event_id=event_id,
                bucket_id=bucket_id,
                decision=decision,
                reason_codes=list(reason_codes),
                detail=dict(detail or {}),
                model_version=model_version,
                strategy_version=strategy_version,
                created_at_utc=_ensure_utc(now),
            )
        )

    async def list_audit(self, *, limit: int = 200, event_id: str | None = None) -> list[AuditEntry]:
        if not self._audit_log or limit <= 0:
            return []
        if event_id is None:
            return list(reversed(self._audit_log[-limit:]))
        out: list[AuditEntry] = []
        for entry in reversed(self._audit_log):
            if entry.event_id == event_id:
                out.append(entry)
                if len(out) >= limit:
                    break
        return out

    # ---- signals --------------------------------------------------------------------------
    async def insert_signal(self, s: SignalCard) -> None:
        seq = self._next_signal_seq
        self._next_signal_seq += 1
        self._signals.append((_iso_key(s.created_at_utc), seq, s))

    async def list_signals(self, *, limit: int = 200) -> list[SignalCard]:
        if limit <= 0 or not self._signals:
            return []
        ordered = sorted(self._signals, key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in ordered[:limit]]

    async def latest_entry_fair(
        self,
        event_id: str,
        bucket_id: str,
        outcome_side: Literal["YES", "NO"] = "YES",
    ) -> float | None:
        best_key: tuple[str, int] | None = None
        best_fair: float | None = None
        for ts_key, seq, s in self._signals:
            if (
                s.event_id == event_id
                and s.bucket_id == bucket_id
                and s.side == "BUY"
                and s.outcome_side == outcome_side
            ):
                k = (ts_key, seq)
                if best_key is None or k > best_key:
                    best_key = k
                    best_fair = float(s.fair_probability)
        return best_fair

    # ---- orders ---------------------------------------------------------------------------
    async def insert_order(self, o: MakerOrder) -> None:
        prev = self._orders.get(o.order_id)
        if prev is not None:
            prev_ord = prev[2]
            prev_bucket = self._resting_by_event.get(prev_ord.event_id)
            if prev_bucket is not None:
                prev_bucket.pop(prev_ord.order_id, None)
                if not prev_bucket:
                    del self._resting_by_event[prev_ord.event_id]

        seq = self._next_order_seq
        self._next_order_seq += 1
        stored = o.model_copy()
        self._orders[stored.order_id] = (_iso_key(stored.created_at_utc), seq, stored)
        if stored.status in _RESTING_STATUSES:
            self._resting_by_event.setdefault(stored.event_id, {})[stored.order_id] = stored

    async def set_order_status(self, order_id: str, status: str, now: datetime) -> None:
        entry = self._orders.get(order_id)
        if entry is None:
            return
        ts_key, seq, ord_obj = entry
        updated = ord_obj.model_copy(update={"status": status, "updated_at_utc": _ensure_utc(now)})
        self._orders[order_id] = (ts_key, seq, updated)
        ev_resting = self._resting_by_event.get(updated.event_id)
        if status in _RESTING_STATUSES:
            self._resting_by_event.setdefault(updated.event_id, {})[order_id] = updated
        elif ev_resting is not None:
            ev_resting.pop(order_id, None)
            if not ev_resting:
                del self._resting_by_event[updated.event_id]

    async def list_orders(
        self,
        *,
        status: str | None = None,
        event_id: str | None = None,
        limit: int = 500,
    ) -> list[MakerOrder]:
        if limit <= 0 or not self._orders:
            return []
        items = [
            entry
            for entry in self._orders.values()
            if (status is None or entry[2].status == status)
            and (event_id is None or entry[2].event_id == event_id)
        ]
        items.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in items[:limit]]

    async def list_resting_orders(self, event_id: str | None = None) -> list[MakerOrder]:
        if not self._resting_by_event:
            return []
        if event_id is not None:
            ev_map = self._resting_by_event.get(event_id)
            if not ev_map:
                return []
            if len(ev_map) == 1:
                return list(ev_map.values())
            entries = [self._orders[oid] for oid in ev_map]
        else:
            entries = [
                self._orders[oid]
                for ev_map in self._resting_by_event.values()
                for oid in ev_map
            ]
        if len(entries) > 1:
            entries.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in entries]

    def has_resting_orders_for_event(self, event_id: str) -> bool:
        """Fast O(1) check for replay sub-bar gating."""
        return bool(self._resting_by_event.get(event_id))

    def resting_bucket_keys_for_event(self, event_id: str) -> dict[str, list[MakerOrder]]:
        """Fast bucket-grouped view of resting orders for one event."""
        ev_map = self._resting_by_event.get(event_id)
        if not ev_map:
            return {}
        out: dict[str, list[MakerOrder]] = {}
        entries = sorted((self._orders[oid] for oid in ev_map), key=lambda item: (item[0], item[1]))
        for _, _, o in entries:
            out.setdefault(o.bucket_id, []).append(o)
        return out

    async def filled_shares_by_order(self) -> dict[str, float]:
        return dict(self._fills_by_order)

    # ---- fills / positions ----------------------------------------------------------------
    def _rebuild_fill_indexes_for_eb(self, eb_key: tuple[str, str]) -> None:
        self._fills_dirty_eb.discard(eb_key)
        ev_id, _bk_id = eb_key
        all_for_eb = [
            entry
            for entry in self._fills_by_id.values()
            if entry[2].event_id == ev_id and entry[2].bucket_id == _bk_id
        ]
        all_for_eb.sort(key=lambda item: (item[0], item[1]), reverse=True)
        fills_sorted = [item[2] for item in all_for_eb]
        self._fills_by_event_bucket[eb_key] = fills_sorted
        self._buy_fills_by_event_bucket[eb_key] = [f for f in fills_sorted if f.side == "BUY"]

    def _index_fill_replace(self, fill: FillRecord, prev_fill: FillRecord | None) -> None:
        if prev_fill is not None:
            prev_total = self._fills_by_order.get(prev_fill.order_id, 0.0) - prev_fill.fill_shares
            if abs(prev_total) <= 1e-12:
                self._fills_by_order.pop(prev_fill.order_id, None)
            else:
                self._fills_by_order[prev_fill.order_id] = prev_total
            prev_eb = (prev_fill.event_id, prev_fill.bucket_id)
            self._fills_dirty_eb.add(prev_eb)
            prev_ebo = (prev_fill.event_id, prev_fill.bucket_id, prev_fill.outcome_side)
            if prev_ebo in self._fills_by_eb_outcome:
                self._fills_by_eb_outcome[prev_ebo] = [
                    e for e in self._fills_by_eb_outcome[prev_ebo] if e[2].fill_id != prev_fill.fill_id
                ]
            if prev_fill.event_id in self._fills_by_event:
                self._fills_by_event[prev_fill.event_id] = [
                    f for f in self._fills_by_event[prev_fill.event_id] if f.fill_id != prev_fill.fill_id
                ]

        self._fills_by_order[fill.order_id] = self._fills_by_order.get(fill.order_id, 0.0) + fill.fill_shares
        eb_key = (fill.event_id, fill.bucket_id)
        if prev_fill is None:
            self._fills_by_event.setdefault(fill.event_id, []).append(fill)
            eb_list = self._fills_by_event_bucket.setdefault(eb_key, [])
            if eb_list and _iso_key(fill.filled_at_utc) < _iso_key(eb_list[-1].filled_at_utc):
                self._fills_dirty_eb.add(eb_key)
            eb_list.append(fill)
            if fill.side == "BUY":
                buy_list = self._buy_fills_by_event_bucket.setdefault(eb_key, [])
                if buy_list and _iso_key(fill.filled_at_utc) < _iso_key(buy_list[-1].filled_at_utc):
                    self._fills_dirty_eb.add(eb_key)
                buy_list.append(fill)
        else:
            self._fills_by_event.setdefault(fill.event_id, []).append(fill)
            self._fills_dirty_eb.add(eb_key)

        if fill.side == "BUY":
            k_mv_sv = (fill.event_id, fill.model_version, fill.strategy_version)
            self._buy_order_ids_by_event_mv_sv.setdefault(k_mv_sv, set()).add(fill.order_id)

    async def insert_fill(self, fill: FillRecord, *, commit: bool = True) -> None:
        del commit
        prev_entry = self._fills_by_id.get(fill.fill_id)
        prev_fill = prev_entry[2] if prev_entry is not None else None
        seq = self._next_fill_seq
        self._next_fill_seq += 1
        ts_key = _iso_key(fill.filled_at_utc)
        stored = fill.model_copy()
        self._fills_by_id[stored.fill_id] = (ts_key, seq, stored)
        self._index_fill_replace(stored, prev_fill)
        ebo = (stored.event_id, stored.bucket_id, stored.outcome_side)
        self._fills_by_eb_outcome.setdefault(ebo, []).append((ts_key, seq, stored))

    async def record_fill(self, fill: FillRecord, bucket_label: str) -> PositionRecord | None:
        """Persist a fill, roll into the Bucket position, and mirror StrategyStore accounting."""
        pos = await self.get_open_position(fill.event_id, fill.bucket_id, outcome_side=fill.outcome_side)
        actual_edge_for_audit: float | None = None
        expected_edge_for_audit: float | None = fill.expected_edge

        if fill.side == "BUY":
            if pos is None:
                pos = PositionRecord(
                    position_id=f"pos-{uuid.uuid4().hex[:12]}",
                    event_id=fill.event_id,
                    station_icao=fill.station_icao,
                    bucket_id=fill.bucket_id,
                    bucket_label=bucket_label,
                    outcome_side=fill.outcome_side,
                    shares=0.0,
                    avg_entry_price=fill.fill_price,
                    cost_basis_usd=0.0,
                    mark_price=fill.fill_price,
                    expected_edge=fill.expected_edge,
                    model_version=fill.model_version,
                    strategy_version=fill.strategy_version,
                    updated_at_utc=fill.filled_at_utc,
                )
            prev_shares = pos.shares
            cost = pos.cost_basis_usd + fill.fill_usd
            shares = pos.shares + fill.fill_shares
            if fill.expected_edge is not None and shares > _EPS:
                prev_exp = pos.expected_edge if pos.expected_edge is not None else fill.expected_edge
                pos.expected_edge = round(
                    (prev_exp * prev_shares + fill.expected_edge * fill.fill_shares) / shares,
                    6,
                )
            pos.shares = shares
            pos.cost_basis_usd = cost
            pos.avg_entry_price = cost / shares if shares > 0 else fill.fill_price
            pos.realized_pnl_usd -= fill.fee_usd
            pos.mark_price = fill.fill_price
        else:
            if pos is None:
                await self.insert_fill(fill, commit=True)
                return None
            sold = min(fill.fill_shares, pos.shares)
            realized_delta = (fill.fill_price - pos.avg_entry_price) * sold - fill.fee_usd
            pos.realized_pnl_usd += realized_delta
            if sold > _EPS:
                actual_edge_for_audit = round(realized_delta / sold, 6)
                fill.realized_edge = actual_edge_for_audit
                pos.realized_edge = actual_edge_for_audit
            if pos.expected_edge is not None:
                expected_edge_for_audit = pos.expected_edge
                fill.expected_edge = pos.expected_edge
            pos.shares = max(0.0, pos.shares - sold)
            pos.cost_basis_usd = pos.avg_entry_price * pos.shares
            pos.mark_price = fill.fill_price
            if pos.shares <= _EPS:
                pos.shares = 0.0
                pos.cost_basis_usd = 0.0
                pos.status = "CLOSED"

        await self.insert_fill(fill, commit=False)
        if pos.status == "OPEN":
            upnl = round(pos.shares * pos.mark_price - pos.cost_basis_usd, 6)
            pos.unrealized_pnl_usd = 0.0 if abs(upnl) <= _EPS else upnl
        else:
            pos.unrealized_pnl_usd = 0.0
        pos.updated_at_utc = fill.filled_at_utc
        await self.upsert_position(pos)
        if fill.side == "SELL" and actual_edge_for_audit is not None and self.record_audit:
            await self.add_audit(
                decision=R_TRADE_EDGE_REALIZED,
                reason_codes=[R_TRADE_EDGE_REALIZED],
                model_version=fill.model_version,
                strategy_version=fill.strategy_version,
                now=fill.filled_at_utc,
                event_id=fill.event_id,
                bucket_id=fill.bucket_id,
                detail={
                    "fill_id": fill.fill_id,
                    "order_id": fill.order_id,
                    "outcome_side": fill.outcome_side,
                    "entry_price": round(pos.avg_entry_price, 6),
                    "exit_price": round(fill.fill_price, 6),
                    "shares": round(fill.fill_shares, 6),
                    "expected_edge": expected_edge_for_audit,
                    "actual_edge": actual_edge_for_audit,
                    "edge_diff": (
                        round(actual_edge_for_audit - expected_edge_for_audit, 6)
                        if expected_edge_for_audit is not None
                        else None
                    ),
                    "is_maker": fill.is_maker,
                    "realized_pnl_usd": round(pos.realized_pnl_usd, 6),
                },
            )
        return pos.model_copy()

    async def upsert_position(self, p: PositionRecord) -> None:
        stored = p.model_copy()
        prev = self._positions_by_id.get(stored.position_id)
        if prev is not None:
            # SQLite ON CONFLICT DO UPDATE keeps the original rowid.
            _, seq, prev_pos = prev
            prev_key = (prev_pos.event_id, prev_pos.bucket_id, prev_pos.outcome_side)
            if prev_pos.status == "OPEN":
                self._open_positions_by_key.pop(prev_key, None)
                self._open_positions_by_id.pop(prev_pos.position_id, None)
        else:
            seq = self._next_pos_seq
            self._next_pos_seq += 1
        self._positions_by_id[stored.position_id] = (_iso_key(stored.updated_at_utc), seq, stored)
        cur_key = (stored.event_id, stored.bucket_id, stored.outcome_side)
        if stored.status == "OPEN":
            self._open_positions_by_key[cur_key] = stored
            self._open_positions_by_id[stored.position_id] = stored

    async def get_open_position(
        self,
        event_id: str,
        bucket_id: str,
        outcome_side: Literal["YES", "NO"] = "YES",
    ) -> PositionRecord | None:
        pos = self._open_positions_by_key.get((event_id, bucket_id, outcome_side))
        return None if pos is None else pos.model_copy()

    async def list_positions(
        self, *, status: str | None = None, event_id: str | None = None
    ) -> list[PositionRecord]:
        if not self._positions_by_id:
            return []
        if status == "OPEN" and event_id is None:
            entries = [self._positions_by_id[pid] for pid in self._open_positions_by_id]
        elif status == "OPEN" and event_id is not None:
            entries = [
                self._positions_by_id[pid]
                for pid, pos in self._open_positions_by_id.items()
                if pos.event_id == event_id
            ]
        else:
            entries = [
                entry
                for entry in self._positions_by_id.values()
                if (status is None or entry[2].status == status)
                and (event_id is None or entry[2].event_id == event_id)
            ]
        if len(entries) > 1:
            entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2].model_copy() for item in entries]

    async def mark_position(self, pos: PositionRecord, mark_price: float, now: datetime) -> None:
        pos.mark_price = mark_price
        upnl = round(pos.shares * mark_price - pos.cost_basis_usd, 6)
        pos.unrealized_pnl_usd = 0.0 if abs(upnl) <= _EPS else upnl
        pos.updated_at_utc = now
        await self.upsert_position(pos)

    async def list_fills(
        self,
        *,
        limit: int = 500,
        order_id: str | None = None,
        event_id: str | None = None,
        bucket_id: str | None = None,
        side: str | None = None,
    ) -> list[FillRecord]:
        if limit <= 0 or not self._fills_by_id:
            return []
        if order_id is None and event_id is not None and bucket_id is not None:
            eb_key = (event_id, bucket_id)
            if eb_key in self._fills_dirty_eb:
                self._rebuild_fill_indexes_for_eb(eb_key)
            if side == "BUY":
                items = self._buy_fills_by_event_bucket.get(eb_key)
                if not items:
                    return []
                return list(reversed(items[-limit:]))
            entries = [
                self._fills_by_id[f.fill_id]
                for f in self._fills_by_event_bucket.get(eb_key, ())
                if side is None or f.side == side
            ]
        elif order_id is None and event_id is not None:
            ev_fills = self._fills_by_event.get(event_id)
            if not ev_fills:
                return []
            entries = [
                self._fills_by_id[f.fill_id]
                for f in ev_fills
                if (side is None or f.side == side)
            ]
        else:
            entries = [
                entry
                for entry in self._fills_by_id.values()
                if (order_id is None or entry[2].order_id == order_id)
                and (event_id is None or entry[2].event_id == event_id)
                and (bucket_id is None or entry[2].bucket_id == bucket_id)
                and (side is None or entry[2].side == side)
            ]
        if len(entries) > 1:
            entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in entries[:limit]]

    def get_buy_fills_for_bucket(self, event_id: str, bucket_id: str) -> list[FillRecord]:
        """Fast helper for replay sub-bar CLV horizon gating (no sorting)."""
        eb_key = (event_id, bucket_id)
        if eb_key in self._fills_dirty_eb:
            self._rebuild_fill_indexes_for_eb(eb_key)
        return self._buy_fills_by_event_bucket.get(eb_key, [])

    async def last_buy_fill_time(
        self,
        event_id: str,
        bucket_id: str,
        outcome_side: Literal["YES", "NO"] = "YES",
    ) -> datetime | None:
        ebo = (event_id, bucket_id, outcome_side)
        entries = self._fills_by_eb_outcome.get(ebo)
        if not entries:
            return None
        best_iso: str | None = None
        best_dt: datetime | None = None
        for ts_key, _, f in entries:
            if f.side != "BUY":
                continue
            if best_iso is None or ts_key > best_iso:
                best_iso = ts_key
                best_dt = _ensure_utc(f.filled_at_utc)
        return best_dt

    async def entry_fee_per_share(
        self,
        event_id: str,
        bucket_id: str,
        outcome_side: Literal["YES", "NO"] = "YES",
    ) -> float:
        entries = self._fills_by_eb_outcome.get((event_id, bucket_id, outcome_side))
        if not entries:
            return 0.0
        ordered = sorted(entries, key=lambda item: (item[0], item[1]))
        open_shares = 0.0
        buy_shares = 0.0
        buy_fees = 0.0
        for _, _, f in ordered:
            sh = float(f.fill_shares)
            if f.side == "BUY":
                open_shares += sh
                buy_shares += sh
                buy_fees += float(f.fee_usd)
            else:
                open_shares = max(0.0, open_shares - sh)
                if open_shares <= _EPS:
                    open_shares = 0.0
                    buy_shares = 0.0
                    buy_fees = 0.0
        return buy_fees / buy_shares if buy_shares > _EPS else 0.0

    # ---- CLV ------------------------------------------------------------------------------
    async def insert_clv(self, c: ClvSnapshot) -> bool:
        if c.clv_id in self._clv_by_id:
            return False
        seq = self._next_clv_seq
        self._next_clv_seq += 1
        self._clv_by_id[c.clv_id] = (_iso_key(c.captured_at_utc), seq, c.model_copy())
        return True

    async def list_clv(self, *, limit: int = 500, fill_id: str | None = None) -> list[ClvSnapshot]:
        if limit <= 0 or not self._clv_by_id:
            return []
        entries = [
            entry
            for entry in self._clv_by_id.values()
            if fill_id is None or entry[2].fill_id == fill_id
        ]
        entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in entries[:limit]]

    # ---- exposure / cash ------------------------------------------------------------------
    async def resting_buy_usd_by_bucket(
        self,
        *,
        model_version: str | None = None,
        strategy_version: str | None = None,
    ) -> dict[tuple[str, str], float]:
        out: dict[tuple[str, str], float] = {}
        for ev_map in self._resting_by_event.values():
            for o in ev_map.values():
                if o.side != "BUY":
                    continue
                if model_version is not None and o.model_version != model_version:
                    continue
                if strategy_version is not None and o.strategy_version != strategy_version:
                    continue
                remaining = max(0.0, o.size_shares - self._fills_by_order.get(o.order_id, 0.0))
                key = (o.event_id, o.bucket_id)
                out[key] = out.get(key, 0.0) + remaining * o.limit_price
        return out

    async def commitments(
        self,
        *,
        model_version: str | None = None,
        strategy_version: str | None = None,
    ) -> tuple[dict[tuple[str, str], float], float]:
        per_bucket = await self.resting_buy_usd_by_bucket(
            model_version=model_version,
            strategy_version=strategy_version,
        )
        for pos in self._open_positions_by_id.values():
            if model_version is not None and pos.model_version != model_version:
                continue
            if strategy_version is not None and pos.strategy_version != strategy_version:
                continue
            key = (pos.event_id, pos.bucket_id)
            per_bucket[key] = per_bucket.get(key, 0.0) + pos.cost_basis_usd
        return per_bucket, sum(per_bucket.values())

    async def commitments_by_station(
        self,
        *,
        model_version: str | None = None,
        strategy_version: str | None = None,
    ) -> dict[str, float]:
        by_station: dict[str, float] = {}
        for ev_map in self._resting_by_event.values():
            for o in ev_map.values():
                if o.side != "BUY":
                    continue
                if model_version is not None and o.model_version != model_version:
                    continue
                if strategy_version is not None and o.strategy_version != strategy_version:
                    continue
                remaining = max(0.0, o.size_shares - self._fills_by_order.get(o.order_id, 0.0))
                if remaining <= _EPS:
                    continue
                st_key = o.station_icao.strip().upper()
                by_station[st_key] = by_station.get(st_key, 0.0) + remaining * o.limit_price
        for pos in self._open_positions_by_id.values():
            if model_version is not None and pos.model_version != model_version:
                continue
            if strategy_version is not None and pos.strategy_version != strategy_version:
                continue
            st_key = pos.station_icao.strip().upper()
            by_station[st_key] = by_station.get(st_key, 0.0) + pos.cost_basis_usd
        return by_station

    async def realized_pnl(
        self,
        *,
        model_version: str | None = None,
        strategy_version: str | None = None,
    ) -> float:
        total = 0.0
        for _, _, pos in self._positions_by_id.values():
            if model_version is not None and pos.model_version != model_version:
                continue
            if strategy_version is not None and pos.strategy_version != strategy_version:
                continue
            total += pos.realized_pnl_usd
        return float(total)

    async def cash_balance(
        self,
        reference_bankroll: float,
        *,
        model_version: str | None = None,
        strategy_version: str | None = None,
    ) -> float:
        _, total = await self.commitments(
            model_version=model_version,
            strategy_version=strategy_version,
        )
        return (
            reference_bankroll
            + await self.realized_pnl(model_version=model_version, strategy_version=strategy_version)
            - total
        )

    async def portfolio_summary(
        self,
        manifest: StrategyVersionRecord,
        model_version: str,
        now: datetime,
        *,
        positions_override: Sequence[PositionRecord] | None = None,
    ) -> PortfolioSummary:
        sv = manifest.strategy_version
        _, total_committed = await self.commitments(model_version=model_version, strategy_version=sv)
        realized = await self.realized_pnl(model_version=model_version, strategy_version=sv)
        source_positions = (
            positions_override
            if positions_override is not None
            else self._open_positions_by_id.values()
        )
        unrealized = round(
            sum(
                p.unrealized_pnl_usd
                for p in source_positions
                if p.status == "OPEN" and p.model_version == model_version and p.strategy_version == sv
            ),
            6,
        )
        if abs(unrealized) <= _EPS:
            unrealized = 0.0
        cash = manifest.reference_bankroll + realized - total_committed
        reserve = manifest.intraday_cash_reserve_ratio * manifest.reference_bankroll
        clv_vals = [
            c.clv
            for _, _, c in self._clv_by_id.values()
            if c.model_version == model_version and c.strategy_version == sv
        ]
        avg_clv = None if not clv_vals else (sum(clv_vals) / len(clv_vals))
        return PortfolioSummary(
            reference_bankroll_usd=manifest.reference_bankroll,
            cash_balance_usd=round(cash, 6),
            equity_usd=round(manifest.reference_bankroll + realized + unrealized, 6),
            realized_pnl_usd=round(realized, 6),
            unrealized_pnl_usd=unrealized,
            total_city_exposure_usd=round(total_committed, 6),
            intraday_cash_reserve_usd=reserve,
            available_premarket_usd=round(max(0.0, cash - reserve), 6),
            avg_clv=avg_clv,
            active_model_version=model_version,
            active_strategy_version=sv,
            is_paused=self._paused,
            as_of_utc=now,
        )

    async def count_event_buy_entries(
        self,
        event_id: str,
        *,
        model_version: str | None = None,
        strategy_version: str | None = None,
    ) -> int:
        oids: set[str] = set()
        if model_version is not None and strategy_version is not None:
            oids.update(self._buy_order_ids_by_event_mv_sv.get((event_id, model_version, strategy_version), ()))
        else:
            for f in self._fills_by_event.get(event_id, ()):
                if f.side != "BUY":
                    continue
                if model_version is not None and f.model_version != model_version:
                    continue
                if strategy_version is not None and f.strategy_version != strategy_version:
                    continue
                oids.add(f.order_id)
        for o in self._resting_by_event.get(event_id, {}).values():
            if o.side != "BUY" or o.status not in _BUY_ENTRY_COUNT_STATUSES:
                continue
            if model_version is not None and o.model_version != model_version:
                continue
            if strategy_version is not None and o.strategy_version != strategy_version:
                continue
            oids.add(o.order_id)
        return len(oids)
