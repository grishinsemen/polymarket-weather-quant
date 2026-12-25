"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  formatIsoDateInZone,
  formatMetarMinutesAgo,
  formatMoscowHhMm,
} from "@/lib/time";
import { EnsembleFanChart } from "./EnsembleFanChart";
import type {
  CityXRay,
  ClosedPositionItem,
  MakerOrder,
  PositionRecord,
  XRayBucketRow,
} from "@/types/terminal";

interface CityXRayPanelProps {
  xray: CityXRay | null;
  allXrays?: Record<string, CityXRay>;
  closedPositions?: ClosedPositionItem[];
  selectedModelVersion?: string;
  selectedStrategyVersion?: string;
  screenerOrder?: string[];
  serverTimeUtc?: string;
  nowMs?: number;
  onSelectEvent?: (eventId: string) => void;
}

type OutcomeSide = "YES" | "NO";

interface UnifiedOrderItem {
  order: MakerOrder;
  stationIcao: string;
  city: string;
  targetDate: string;
  eventId: string;
  bucketId: string;
  bucketLabel: string;
  outcomeSide: OutcomeSide;
}

interface UnifiedPositionItem {
  position: PositionRecord;
  stationIcao: string;
  stationTimezone: string;
  city: string;
  targetDate: string;
  eventId: string;
  bucketId: string;
  outcomeSide: OutcomeSide;
  openedAtUtc: string;
}

const MONTHS_SHORT = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
];

function formatTargetDate(isoDate: string): string {
  const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(isoDate);
  if (!match) return isoDate;
  const monthIdx = Number(match[2]) - 1;
  const day = Number(match[3]);
  const monthName = MONTHS_SHORT[monthIdx];
  if (!monthName || Number.isNaN(day)) return isoDate;
  return `${monthName} ${day}`;
}

function resolveOrderOutcomeSide(
  explicitSide?: OutcomeSide,
  tokenId?: string,
  noTokenId?: string | null,
): OutcomeSide {
  if (explicitSide === "NO") return "NO";
  if (tokenId && ((noTokenId && tokenId === noTokenId) || tokenId.endsWith(":NO"))) {
    return "NO";
  }
  return "YES";
}

function positionKey(
  stationIcao: string,
  targetDate: string,
  bucketId: string,
  outcomeSide: OutcomeSide,
): string {
  return `${stationIcao}|${targetDate}|${bucketId}|${outcomeSide}`;
}

function collectPortfolioOrdersAndPositions(
  activeXray: CityXRay,
  allXrays?: Record<string, CityXRay>,
  screenerOrder?: string[],
): { orders: UnifiedOrderItem[]; positions: UnifiedPositionItem[] } {
  const source: Record<string, CityXRay> =
    allXrays && Object.keys(allXrays).length > 0
      ? { [activeXray.event.event_id]: activeXray, ...allXrays }
      : { [activeXray.event.event_id]: activeXray };

  const orderedIds =
    screenerOrder && screenerOrder.length > 0
      ? [
          ...screenerOrder.filter((id) => Boolean(source[id])),
          ...Object.keys(source).filter((id) => !screenerOrder.includes(id)),
        ]
      : Object.keys(source);

  const seenOrderIds = new Set<string>();
  const seenPositionIds = new Set<string>();
  const orders: UnifiedOrderItem[] = [];
  const positions: UnifiedPositionItem[] = [];

  for (const eid of orderedIds) {
    const cityXray = source[eid];
    if (!cityXray) continue;
    const stationIcao = cityXray.event.station.icao;
    const stationTimezone = cityXray.event.station.timezone;
    const city = cityXray.event.station.city;
    const targetDate = cityXray.event.local_date;
    const bucketLabelMap = new Map(cityXray.buckets.map((b) => [b.bucket_id, b.label]));
    const firstBuyByBucket = new Map<string, string>();
    for (const fill of cityXray.fills) {
      if (fill.side !== "BUY") continue;
      const prev = firstBuyByBucket.get(fill.bucket_id);
      if (!prev || new Date(fill.filled_at_utc).getTime() < new Date(prev).getTime()) {
        firstBuyByBucket.set(fill.bucket_id, fill.filled_at_utc);
      }
    }
    const noTokenByBucket = new Map(
      cityXray.event.buckets.map((b) => [b.bucket_id, b.no_token_id ?? null]),
    );

    for (const o of cityXray.orders) {
      if ((o.status === "OPEN" || o.status === "PARTIAL") && !seenOrderIds.has(o.order_id)) {
        seenOrderIds.add(o.order_id);
        orders.push({
          order: o,
          stationIcao,
          city,
          targetDate,
          eventId: eid,
          bucketId: o.bucket_id,
          bucketLabel: bucketLabelMap.get(o.bucket_id) ?? o.bucket_id,
          outcomeSide: resolveOrderOutcomeSide(
            o.outcome_side,
            o.token_id,
            noTokenByBucket.get(o.bucket_id),
          ),
        });
      }
    }

    for (const b of cityXray.buckets) {
      if (
        b.resting_order &&
        (b.resting_order.status === "OPEN" || b.resting_order.status === "PARTIAL") &&
        !seenOrderIds.has(b.resting_order.order_id)
      ) {
        seenOrderIds.add(b.resting_order.order_id);
        orders.push({
          order: b.resting_order,
          stationIcao,
          city,
          targetDate,
          eventId: eid,
          bucketId: b.bucket_id,
          bucketLabel: b.label,
          outcomeSide: resolveOrderOutcomeSide(
            b.resting_order.outcome_side,
            b.resting_order.token_id,
            noTokenByBucket.get(b.bucket_id),
          ),
        });
      }

      if (
        b.open_position &&
        b.open_position.status === "OPEN" &&
        !seenPositionIds.has(b.open_position.position_id)
      ) {
        seenPositionIds.add(b.open_position.position_id);
        positions.push({
          position: b.open_position,
          stationIcao,
          stationTimezone,
          city,
          targetDate,
          eventId: eid,
          bucketId: b.bucket_id,
          outcomeSide: b.open_position.outcome_side ?? "YES",
          openedAtUtc:
            b.open_position.opened_at_utc ??
            firstBuyByBucket.get(b.bucket_id) ??
            b.open_position.updated_at_utc,
        });
      }
    }
  }

  return { orders, positions };
}

function fmtPct(prob: number): string {
  return `${(prob * 100).toFixed(1)}%`;
}

function fmtPrice(val: number | null): string {
  return val === null ? "—" : `${(val * 100).toFixed(0)}¢`;
}

function normalizeZero(val: number): number {
  return Math.abs(val) < 1e-6 ? 0 : val;
}

function fmtSignedUsd(val: number): string {
  const normalized = normalizeZero(val);
  if (normalized < 0) return `-$${Math.abs(normalized).toFixed(2)}`;
  return `+$${normalized.toFixed(2)}`;
}

function round4(val: number): number {
  return Math.round(val * 10_000) / 10_000;
}

function deriveNoRowMetrics(b: XRayBucketRow): {
  fairNo: number;
  noBid: number | null;
  noAsk: number | null;
  noNetEdge: number;
} {
  const fairNo = b.is_impossible
    ? 1.0
    : Math.max(0, Math.min(1, round4(1 - b.fair_probability)));
  const noBid =
    b.best_ask !== null && b.best_ask > 0 && b.best_ask < 1
      ? round4(1 - b.best_ask)
      : null;
  const noAsk =
    b.best_bid !== null && b.best_bid > 0 && b.best_bid < 1
      ? round4(1 - b.best_bid)
      : null;
  if (typeof b.no_net_edge === "number" && Number.isFinite(b.no_net_edge)) {
    return { fairNo, noBid, noAsk, noNetEdge: b.no_net_edge };
  }
  if (b.is_impossible || noBid === null || fairNo <= 0) {
    return { fairNo, noBid, noAsk, noNetEdge: 0 };
  }
  const noRef =
    noAsk !== null && noAsk - noBid > 0.01 + 1e-9
      ? Math.min(0.99, noBid + 0.01)
      : Math.min(0.99, noBid);
  return {
    fairNo,
    noBid,
    noAsk,
    noNetEdge: round4(fairNo - noRef),
  };
}

function parseBucketLabelBounds(label: string): [number, number] | null {
  const lower = label.toLowerCase();
  const rangeMatch = label.match(/(-?\d+(?:\.\d+)?)\s*[-–]\s*(-?\d+(?:\.\d+)?)/);
  if (rangeMatch) {
    const lo = Number(rangeMatch[1]);
    const hi = Number(rangeMatch[2]);
    if (Number.isFinite(lo) && Number.isFinite(hi)) {
      const isInt = Number.isInteger(lo) && Number.isInteger(hi);
      return isInt ? [lo - 0.5, hi + 0.5] : [lo, hi];
    }
  }
  const singleMatch = label.match(/-?\d+(?:\.\d+)?/);
  if (!singleMatch) return null;
  const val = Number(singleMatch[0]);
  if (!Number.isFinite(val)) return null;
  const isInt = Number.isInteger(val);
  if (lower.includes("below") || lower.includes("less") || lower.includes("under") || lower.includes("≤") || lower.includes("<=")) {
    return [Number.NEGATIVE_INFINITY, isInt ? val + 0.5 : val];
  }
  if (lower.includes("higher") || lower.includes("above") || lower.includes("more") || lower.includes("over") || lower.includes("≥") || lower.includes(">=")) {
    return [isInt ? val - 0.5 : val, Number.POSITIVE_INFINITY];
  }
  return isInt ? [val - 0.5, val + 0.5] : [val, val];
}

function computeMarketModeAndMean(buckets: XRayBucketRow[]): {
  modeIdx: number | null;
  marketMean: number | null;
} {
  const n = buckets.length;
  if (n === 0) return { modeIdx: null, marketMean: null };
  const eps = 1e-9;
  const mids: (number | null)[] = [];
  let validCount = 0;
  let midSum = 0;

  for (const b of buckets) {
    const mid =
      b.midpoint !== null
        ? b.midpoint
        : b.best_bid !== null && b.best_ask !== null
          ? (b.best_bid + b.best_ask) / 2
          : null;
    const spread =
      b.spread !== null
        ? b.spread
        : b.best_bid !== null && b.best_ask !== null
          ? b.best_ask - b.best_bid
          : null;
    if (
      mid !== null &&
      b.best_bid !== null &&
      b.best_ask !== null &&
      spread !== null &&
      spread <= 0.25 + eps &&
      mid >= 0
    ) {
      mids.push(mid);
      validCount += 1;
      midSum += mid;
    } else {
      mids.push(null);
    }
  }

  const minReqCovered = Math.max(3, Math.floor(0.6 * n));
  const coveredOk =
    validCount >= minReqCovered || (validCount >= 3 && midSum >= 0.8 - eps);
  const validBookDist =
    coveredOk && midSum >= 0.8 - eps && midSum <= 1.35 + eps;

  let modeIdx: number | null = null;
  if (validCount >= 1) {
    let bestIdx = -1;
    let bestMid = -1;
    for (let i = 0; i < n; i++) {
      const m = mids[i];
      if (m !== null && m > bestMid) {
        bestMid = m;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0 && (validBookDist || bestMid >= 0.25 - eps)) {
      modeIdx = bestIdx;
    }
  }

  if (!validBookDist) {
    return { modeIdx, marketMean: null };
  }

  const parsedBounds = buckets.map((b) => parseBucketLabelBounds(b.label));
  if (parsedBounds.some((x) => x === null)) {
    return { modeIdx, marketMean: null };
  }
  const finiteWidths = parsedBounds
    .filter(
      (b): b is [number, number] =>
        b !== null && Number.isFinite(b[0]) && Number.isFinite(b[1]),
    )
    .map(([lo, hi]) => hi - lo)
    .sort((a, b) => a - b);
  const step =
    finiteWidths.length > 0 ? finiteWidths[Math.floor(finiteWidths.length / 2)] : 1.0;

  const centers = (parsedBounds as [number, number][]).map(([lo, hi]) => {
    if (Number.isFinite(lo) && Number.isFinite(hi)) return 0.5 * (lo + hi);
    if (Number.isFinite(hi)) return hi - 0.5 * step;
    if (Number.isFinite(lo)) return lo + 0.5 * step;
    return 0;
  });

  const pRaw = mids.map((m) => (m !== null ? Math.max(1e-4, m / midSum) : 1e-4));
  const pSum = pRaw.reduce((a, x) => a + x, 0);
  if (pSum <= eps) return { modeIdx, marketMean: null };
  const mu = centers.reduce((acc, c, idx) => acc + (pRaw[idx] / pSum) * c, 0);
  return {
    modeIdx,
    marketMean: Number.isFinite(mu) ? Math.round(mu * 100) / 100 : null,
  };
}

export function CityXRayPanel({
  xray,
  allXrays,
  closedPositions = [],
  selectedModelVersion,
  selectedStrategyVersion,
  screenerOrder,
  serverTimeUtc,
  nowMs,
  onSelectEvent,
}: CityXRayPanelProps) {
  const [isHistoryOpen, setIsHistoryOpen] = useState(true);
  const [isFaqOpen, setIsFaqOpen] = useState(false);
  const [quoteSide, setQuoteSide] = useState<OutcomeSide>("NO");
  const [historyScope, setHistoryScope] = useState<"all" | "current">("current");
  const [panelFilter, setPanelFilter] = useState<"all" | "orders" | "positions">("all");
  const [panelSort, setPanelSort] = useState<"date" | "usd" | null>(null);
  const faqContainerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!isFaqOpen) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setIsFaqOpen(false);
      }
    };
    const handlePointerDown = (event: MouseEvent) => {
      if (
        faqContainerRef.current &&
        !faqContainerRef.current.contains(event.target as Node)
      ) {
        setIsFaqOpen(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    document.addEventListener("mousedown", handlePointerDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("mousedown", handlePointerDown);
    };
  }, [isFaqOpen]);

  if (!xray) {
    return (
      <section className="rounded-lg border border-[#1c2638] bg-[#0d131f] p-8 text-center text-xs text-slate-500">
        Select a Weather Event from the Screener to inspect its 11-Bucket X-Ray.
      </section>
    );
  }

  const effectiveNowMs =
    nowMs ?? (serverTimeUtc ? new Date(serverTimeUtc).getTime() : Date.now());

  const hasExactNoDepth = xray.buckets.some(
    (b) =>
      typeof b.no_bid_depth_usd === "number" ||
      typeof b.no_ask_depth_usd === "number",
  );
  const useNoDepth = quoteSide === "NO" && hasExactNoDepth;
  const maxDepth = Math.max(
    1,
    ...xray.buckets.map((b) =>
      useNoDepth
        ? Math.max(b.no_bid_depth_usd ?? 0, b.no_ask_depth_usd ?? 0)
        : Math.max(b.bid_depth_usd, b.ask_depth_usd),
    ),
  );
  const maxProb = Math.max(0.05, ...xray.buckets.map((b) => b.fair_probability));
  const { modeIdx: marketModeIdx, marketMean: clientMarketMean } =
    computeMarketModeAndMean(xray.buckets);
  const resolvedMarketMean = xray.ensemble_fan.market_mean ?? clientMarketMean;

  const { orders: unifiedOrders, positions: unifiedPositions } =
    collectPortfolioOrdersAndPositions(xray, allXrays, screenerOrder);

  const noTokenBySelectedBucket = new Map(
    xray.event.buckets.map((b) => [b.bucket_id, b.no_token_id ?? null]),
  );

  // Single source of truth for selected event's Locked $ and Bucket POS badges,
  // filtered strictly by (eventId, stationIcao, targetDate, bucketId, outcomeSide).
  const selectedIcao = xray.event.station.icao;
  const selectedDate = xray.event.local_date;
  const selectedEventPositions = unifiedPositions.filter(
    (item) =>
      item.eventId === xray.event.event_id &&
      item.stationIcao === selectedIcao &&
      item.targetDate === selectedDate,
  );
  const selectedEventBuyOrders = unifiedOrders.filter(
    (item) =>
      item.eventId === xray.event.event_id &&
      item.stationIcao === selectedIcao &&
      item.targetDate === selectedDate &&
      item.order.side === "BUY",
  );
  const selectedPositionByKey = new Map<string, PositionRecord>(
    selectedEventPositions.map((item) => [
      positionKey(item.stationIcao, item.targetDate, item.bucketId, item.outcomeSide),
      item.position,
    ]),
  );
  const selectedLockedUsd =
    selectedEventPositions.reduce((acc, item) => acc + item.position.cost_basis_usd, 0) +
    selectedEventBuyOrders.reduce((acc, item) => acc + item.order.size_usd, 0);

  // Only display METAR readings belonging to the selected event's local date at the station
  const eventLatestMetar =
    xray.latest_metar &&
    formatIsoDateInZone(xray.latest_metar.observed_at_utc, xray.event.station.timezone) ===
      xray.event.local_date
      ? xray.latest_metar
      : null;

  const latestMetarTempInUnit = eventLatestMetar
    ? xray.event.unit === "F"
      ? (eventLatestMetar.temp_c * 9) / 5 + 32
      : eventLatestMetar.temp_c
    : null;

  const firstBuyFillByBucket = new Map<string, string>();
  for (const fill of xray.fills) {
    if (fill.side !== "BUY") continue;
    const prev = firstBuyFillByBucket.get(fill.bucket_id);
    if (!prev || new Date(fill.filled_at_utc).getTime() < new Date(prev).getTime()) {
      firstBuyFillByBucket.set(fill.bucket_id, fill.filled_at_utc);
    }
  }
  const positionMarkers = selectedEventPositions.map(({ position: p }) => ({
    positionId: p.position_id,
    bucketLabel: p.bucket_label,
    openedAtUtc:
      p.opened_at_utc ?? firstBuyFillByBucket.get(p.bucket_id) ?? p.updated_at_utc,
    entryPrice: p.avg_entry_price,
    shares: p.shares,
    costBasisUsd: p.cost_basis_usd,
  }));
  const selectedEventOrders = unifiedOrders.filter(
    (item) =>
      item.eventId === xray.event.event_id &&
      item.stationIcao === selectedIcao &&
      item.targetDate === selectedDate,
  );
  const orderMarkers = selectedEventOrders.map((item) => ({
    orderId: item.order.order_id,
    bucketLabel: item.bucketLabel,
    side: item.order.side,
    outcomeSide: item.outcomeSide,
    limitPrice: item.order.limit_price,
    sizeUsd: item.order.size_usd,
  }));

  return (
    <section
      data-testid="city-xray-panel"
      className="rounded-lg border border-[#1c2638] bg-[#0d131f] space-y-4 p-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#1c2638] pb-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="font-mono-tabular text-base font-bold text-sky-400">
              {xray.event.station.icao}
            </span>
            <h2 className="text-sm font-semibold text-slate-100">{xray.event.title}</h2>
            <span
              className={`inline-block whitespace-nowrap text-[10px] font-semibold px-1.5 py-0.5 rounded border ${
                xray.model_badge === "MOS ML"
                  ? "bg-violet-950/60 text-violet-300 border-violet-700/60"
                  : "bg-slate-800 text-slate-300 border-slate-700"
              }`}
            >
              {xray.model_badge}
            </span>
          </div>
          <div className="text-[11px] font-mono-tabular text-slate-400 mt-1">
            {xray.event.station.name} • {xray.event.station.lat.toFixed(4)},{" "}
            {xray.event.station.lon.toFixed(4)} ({xray.event.station.elevation_m}m) •{" "}
            <span data-testid="xray-locked-usd">Locked ${selectedLockedUsd.toFixed(2)}</span>
          </div>
          {eventLatestMetar && (
            <div
              data-testid="xray-metar-line"
              className="text-[10px] font-mono-tabular text-emerald-400/90 mt-1"
            >
              {eventLatestMetar.raw_report}{" "}
              <span className="text-slate-400">
                {formatMetarMinutesAgo(eventLatestMetar.observed_at_utc, effectiveNowMs)}
              </span>
            </div>
          )}
        </div>
        <div className="flex items-center gap-2 self-start">
          <div ref={faqContainerRef} className="relative">
            <button
              type="button"
              data-testid="xray-orderbook-faq-btn"
              aria-expanded={isFaqOpen}
              aria-label="Как читать таблицу стакана и Fair Probability"
              title="Шпаргалка: Fair Probability, Bid / Ask и ордера"
              onClick={() => setIsFaqOpen((prev) => !prev)}
              className={`w-6 h-6 inline-flex items-center justify-center rounded border font-mono-tabular text-[11px] font-bold transition-colors ${
                isFaqOpen
                  ? "bg-sky-900/60 text-sky-200 border-sky-500/70"
                  : "bg-[#111927] text-slate-300 border-[#26344d] hover:text-sky-300 hover:border-sky-700/70"
              }`}
            >
              ?
            </button>

            {isFaqOpen && (
              <div
                data-testid="xray-orderbook-faq-popover"
                role="dialog"
                aria-label="Шпаргалка по таблице стакана"
                className="absolute right-0 top-full mt-2 z-30 w-[min(640px,calc(100vw-3rem))] rounded-lg border border-sky-800/70 bg-[#0a101b]/95 backdrop-blur-sm p-3 text-[11px] leading-relaxed text-slate-300 shadow-2xl shadow-black/80 space-y-2.5"
              >
                <div className="flex items-center justify-between gap-2 border-b border-[#1c2638] pb-2">
                  <div className="flex items-center gap-2">
                    <span className="inline-flex h-4 w-4 items-center justify-center rounded bg-sky-950 text-[10px] font-bold text-sky-300 border border-sky-800/70">
                      ?
                    </span>
                    <span className="font-semibold text-slate-100">
                      Как читать таблицу стакана
                    </span>
                    <span className="text-[10px] text-slate-400">
                      (переключатель NO / YES сверху таблицы; по умолчанию NO)
                    </span>
                  </div>
                  <button
                    type="button"
                    data-testid="xray-orderbook-faq-close"
                    aria-label="Закрыть шпаргалку"
                    onClick={() => setIsFaqOpen(false)}
                    className="px-1.5 py-0.5 rounded text-slate-400 hover:text-slate-100 hover:bg-[#142033]"
                  >
                    ✕
                  </button>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                  <div className="rounded border border-[#182132] bg-[#0d1422] p-2.5 space-y-1">
                    <div className="font-semibold text-sky-300">
                      1. Fair Probability (%) = честная цена исхода в центах
                    </div>
                    <p className="text-slate-300">
                      В режиме <span className="font-mono-tabular text-cyan-300">NO</span> показана
                      вероятность <span className="font-mono-tabular">Fair NO = 100% − Fair YES</span>,
                      в режиме <span className="font-mono-tabular text-sky-300">YES</span> —{" "}
                      <span className="font-mono-tabular">Fair YES</span>. С фильтром{" "}
                      <span className="font-mono-tabular text-emerald-300">min Edge ≥ +5¢</span>{" "}
                      мейкерская покупка интересна минимум на 5¢ дешевле честной цены.
                    </p>
                  </div>

                  <div className="rounded border border-[#182132] bg-[#0d1422] p-2.5 space-y-1">
                    <div className="font-semibold text-slate-100">
                      2. Bid / Ask, Depth и MODE / d=1, d=2
                    </div>
                    <p className="text-slate-300">
                      <span className="font-semibold text-emerald-400">Зелёный BID (слева)</span> —
                      покупатели выбранного исхода,{" "}
                      <span className="font-semibold text-rose-400">Красный ASK (справа)</span> —
                      продавцы. <span className="font-semibold text-amber-300">MODE</span> —
                      рыночный пик (макс. цена YES),{" "}
                      <span className="font-mono-tabular text-slate-100">d=1 / d=2</span> — шаги до
                      моды (US/EU: <span className="font-mono-tabular">d≥2</span>, Азия/LOWEST:{" "}
                      <span className="font-mono-tabular">d≥1</span>).
                    </p>
                  </div>

                  <div className="rounded border border-[#182132] bg-[#0d1422] p-2.5 space-y-1">
                    <div className="font-semibold text-slate-100">
                      3. Куда смотреть и как ставит бот (Post-Only, 0% комиссия)
                    </div>
                    <p className="text-slate-300">
                      Сравнивайте <span className="text-cyan-300">Fair NO</span> с{" "}
                      <span className="font-mono-tabular">NO Bid / Ask</span>. Если{" "}
                      <span className="text-cyan-300">Fair NO</span> заметно{" "}
                      <span className="text-emerald-300">выше</span> рынка (напр.{" "}
                      <span className="font-mono-tabular">87.5%</span> против{" "}
                      <span className="font-mono-tabular">78¢ / 83¢</span>) — бот встаёт мейкером{" "}
                      <span className="font-mono-tabular text-sky-300">BUY NO</span> по{" "}
                      <span className="font-mono-tabular">NO BID + 1¢</span> (79¢).
                    </p>
                  </div>

                  <div className="rounded border border-[#182132] bg-[#0d1422] p-2.5 space-y-1">
                    <div className="font-semibold text-slate-100">
                      4. Как NO связан с YES (зеркало через 100¢)
                    </div>
                    <p className="text-slate-300">
                      <span className="font-mono-tabular text-cyan-300">
                        NO Bid = 100¢ − YES Ask
                      </span>
                      ,{" "}
                      <span className="font-mono-tabular text-cyan-300">
                        NO Ask = 100¢ − YES Bid
                      </span>
                      . На графике-веере ниже чипы{" "}
                      <span className="font-mono-tabular text-violet-300">WN3</span> и{" "}
                      <span className="font-mono-tabular text-indigo-300">MKT</span> показывают
                      прогноз WeatherNext 3 (среднее и p10–p90) и центр рынка.
                    </p>
                  </div>
                </div>

                <div className="rounded border border-[#182132] bg-[#0d1422] px-2.5 py-2 text-[10.5px] text-slate-300 flex flex-wrap gap-x-4 gap-y-1">
                  <span>
                    <span className="font-semibold text-cyan-300">Net Edge</span> — запас выгоды по
                    выбранной стороне (<span className="font-mono-tabular">Fair − мейкерская покупка</span>;
                    подсвечен <span className="font-mono-tabular">≥ +5¢</span>).
                  </span>
                  <span>
                    <span className="font-semibold text-slate-200">ZEROED</span> — бакет уже
                    невозможен по фактическому <span className="font-mono-tabular">METAR</span>{" "}
                    дня.
                  </span>
                </div>
              </div>
            )}
          </div>
          <a
            href={xray.event.url}
            target="_blank"
            rel="noreferrer"
            className="text-[11px] px-2.5 py-1 rounded bg-[#142033] text-sky-300 border border-sky-800/60 hover:bg-[#1a2942]"
          >
            Polymarket Event
          </a>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 -mb-2">
        <div className="flex items-center gap-2">
          <div
            data-testid="xray-side-toggle"
            className="inline-flex rounded bg-[#0a101b] p-0.5 border border-[#1c2638] text-[10px] font-mono-tabular"
          >
            <button
              type="button"
              data-testid="xray-side-no"
              onClick={() => setQuoteSide("NO")}
              className={`px-2 py-0.5 rounded transition-colors ${
                quoteSide === "NO"
                  ? "bg-cyan-600 text-white font-semibold"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              NO Edge
            </button>
            <button
              type="button"
              data-testid="xray-side-yes"
              onClick={() => setQuoteSide("YES")}
              className={`px-2 py-0.5 rounded transition-colors ${
                quoteSide === "YES"
                  ? "bg-emerald-600 text-white font-semibold"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              YES Edge
            </button>
          </div>
          <span className="text-[10px] font-mono-tabular text-slate-500">
            {quoteSide === "NO"
              ? "NO quotes & maker edge (100¢ − YES)"
              : "YES quotes & maker edge"}
          </span>
        </div>
        {marketModeIdx !== null && (
          <span className="text-[10px] font-mono-tabular text-slate-400">
            Market Mode:{" "}
            <span className="text-amber-300 font-semibold">
              {xray.buckets[marketModeIdx]?.label}
            </span>
          </span>
        )}
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            <tr className="border-b border-[#1c2638] bg-[#0a101b] text-[10px] uppercase tracking-wider text-slate-400">
              <th className="px-2.5 py-2 font-medium">Bucket</th>
              <th className="px-2.5 py-2 font-medium w-40">
                {quoteSide === "NO" ? "Fair NO" : "Fair Probability"}
              </th>
              <th className="px-2.5 py-2 font-medium text-right">
                {quoteSide === "NO" ? "NO Bid / Ask" : "Bid / Ask"}
              </th>
              <th className="px-2.5 py-2 font-medium w-44 text-center">
                {useNoDepth ? "Depth (Top-5 NO)" : "Depth (Top-5)"}
              </th>
              <th className="px-2.5 py-2 font-medium text-right">
                {quoteSide === "NO" ? "NO Net Edge" : "Net Edge"}
              </th>
              <th className="px-2.5 py-2 font-medium text-right">State</th>
            </tr>
          </thead>
          <tbody>
            {xray.buckets.map((b, idx) => {
              const noMetrics = deriveNoRowMetrics(b);
              const isNo = quoteSide === "NO";
              const displayFair = isNo ? noMetrics.fairNo : b.fair_probability;
              const fairPctWidth = isNo
                ? displayFair * 100
                : (b.fair_probability / maxProb) * 100;
              const displayBid = isNo ? noMetrics.noBid : b.best_bid;
              const displayAsk = isNo ? noMetrics.noAsk : b.best_ask;
              const displayBidDepth = useNoDepth
                ? (b.no_bid_depth_usd ?? 0)
                : b.bid_depth_usd;
              const displayAskDepth = useNoDepth
                ? (b.no_ask_depth_usd ?? 0)
                : b.ask_depth_usd;
              const bidDepthWidth = (displayBidDepth / maxDepth) * 100;
              const askDepthWidth = (displayAskDepth / maxDepth) * 100;
              const displayEdge = isNo ? noMetrics.noNetEdge : b.net_edge;
              const isMarketMode = marketModeIdx !== null && idx === marketModeIdx;
              const distFromMode =
                marketModeIdx !== null ? Math.abs(idx - marketModeIdx) : null;
              const orderOutcome = b.resting_order
                ? resolveOrderOutcomeSide(
                    b.resting_order.outcome_side,
                    b.resting_order.token_id,
                    noTokenBySelectedBucket.get(b.bucket_id),
                  )
                : null;
              return (
                <tr
                  key={b.bucket_id}
                  data-testid="xray-bucket-row"
                  className={`border-b border-[#182132] ${
                    b.is_impossible
                      ? "opacity-45 bg-[#080d16]"
                      : isMarketMode
                        ? "bg-amber-950/15 hover:bg-amber-950/25"
                        : "hover:bg-[#111927]"
                  }`}
                >
                  <td
                    className={`px-2.5 py-1.5 font-mono-tabular font-medium text-slate-200 ${
                      isMarketMode ? "border-l-2 border-amber-400/80 pl-2" : ""
                    }`}
                  >
                    <div className="inline-flex items-center gap-1.5 whitespace-nowrap">
                      <span className={b.is_impossible ? "line-through text-slate-500" : ""}>
                        {b.label}
                      </span>
                      {isMarketMode && (
                        <span
                          data-testid={`bucket-mode-badge-${b.bucket_id}`}
                          className="inline-block px-1 py-0.2 rounded text-[9px] font-semibold uppercase tracking-wide bg-amber-950/70 text-amber-300 border border-amber-700/60"
                        >
                          MODE
                        </span>
                      )}
                      {!isMarketMode && distFromMode !== null && !b.is_impossible && (
                        <span
                          data-testid={`bucket-dist-badge-${b.bucket_id}`}
                          className={`text-[9px] font-mono-tabular ${
                            distFromMode === 1 ? "text-amber-400/75" : "text-slate-500"
                          }`}
                        >
                          d={distFromMode}
                        </span>
                      )}
                    </div>
                  </td>

                  <td
                    className="px-2.5 py-1.5"
                    title={`Fair NO ${fmtPct(noMetrics.fairNo)} • Fair YES ${fmtPct(b.fair_probability)}`}
                  >
                    <div className="flex items-center gap-2">
                      <div className="flex-1 h-2 bg-slate-800/80 rounded overflow-hidden">
                        <div
                          className={`h-full ${isNo ? "bg-cyan-400/75" : "bg-sky-400"}`}
                          style={{ width: `${fairPctWidth}%` }}
                        />
                      </div>
                      <span
                        data-testid={`bucket-fair-${b.bucket_id}`}
                        className={`font-mono-tabular text-[11px] w-12 text-right ${
                          isNo ? "text-cyan-300" : "text-sky-300"
                        }`}
                      >
                        {fmtPct(displayFair)}
                      </span>
                    </div>
                  </td>

                  <td
                    data-testid={`bucket-bid-ask-${b.bucket_id}`}
                    className="px-2.5 py-1.5 text-right font-mono-tabular whitespace-nowrap"
                  >
                    <span className="text-emerald-400">{fmtPrice(displayBid)}</span>
                    <span className="text-slate-600 mx-1">/</span>
                    <span className="text-rose-400">{fmtPrice(displayAsk)}</span>
                  </td>

                  <td className="px-2.5 py-1.5">
                    <div className="grid grid-cols-2 gap-1 items-center font-mono-tabular text-[10px]">
                      <div className="flex items-center justify-end gap-1">
                        <span className="text-emerald-400/90">${displayBidDepth.toFixed(0)}</span>
                        <div className="w-12 h-2 bg-slate-800/70 rounded-l overflow-hidden flex justify-end">
                          <div
                            className="h-full bg-emerald-500/70"
                            style={{ width: `${bidDepthWidth}%` }}
                          />
                        </div>
                      </div>
                      <div className="flex items-center gap-1">
                        <div className="w-12 h-2 bg-slate-800/70 rounded-r overflow-hidden">
                          <div
                            className="h-full bg-rose-500/70"
                            style={{ width: `${askDepthWidth}%` }}
                          />
                        </div>
                        <span className="text-rose-400/90">${displayAskDepth.toFixed(0)}</span>
                      </div>
                    </div>
                  </td>

                  <td className="px-2.5 py-1.5 text-right font-mono-tabular whitespace-nowrap">
                    <span
                      data-testid={`bucket-net-edge-${b.bucket_id}`}
                      className={
                        displayEdge >= 0.05
                          ? isNo
                            ? "text-cyan-300 font-semibold"
                            : "text-emerald-400 font-semibold"
                          : "text-slate-400"
                      }
                    >
                      {displayEdge > 0 ? `+${(displayEdge * 100).toFixed(1)}¢` : "—"}
                    </span>
                  </td>

                  <td className="px-2.5 py-1.5 text-right whitespace-nowrap">
                    <div className="inline-flex items-center gap-1 font-mono-tabular text-[10px]">
                      {b.is_impossible && (
                        <span className="inline-block whitespace-nowrap px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700">
                          ZEROED
                        </span>
                      )}
                      {b.resting_order && orderOutcome && (
                        <span
                          data-testid={`bucket-order-badge-${b.bucket_id}`}
                          className="inline-block whitespace-nowrap px-1.5 py-0.5 rounded bg-sky-950/80 text-sky-300 border border-sky-700"
                        >
                          {b.resting_order.side} {orderOutcome} {fmtPrice(b.resting_order.limit_price)}
                        </span>
                      )}
                      {(() => {
                        const bucketPos =
                          selectedPositionByKey.get(
                            positionKey(selectedIcao, selectedDate, b.bucket_id, "YES"),
                          ) ??
                          selectedPositionByKey.get(
                            positionKey(selectedIcao, selectedDate, b.bucket_id, "NO"),
                          );
                        if (!bucketPos) return null;
                        const sidePrefix = bucketPos.outcome_side === "NO" ? "NO " : "";
                        return (
                          <span
                            data-testid={`bucket-pos-badge-${b.bucket_id}`}
                            className="inline-block whitespace-nowrap px-1.5 py-0.5 rounded bg-emerald-950/80 text-emerald-300 border border-emerald-700"
                          >
                            POS {sidePrefix}{fmtPrice(bucketPos.avg_entry_price)} / ${bucketPos.cost_basis_usd.toFixed(2)}
                          </span>
                        );
                      })()}
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <EnsembleFanChart
        fan={xray.ensemble_fan}
        stationTimezone={xray.event.station.timezone}
        eventLocalDate={xray.event.local_date}
        polarity={xray.event.polarity}
        marketMean={resolvedMarketMean}
        serverTimeUtc={serverTimeUtc}
        nowMs={effectiveNowMs}
        latestMetarTempInUnit={latestMetarTempInUnit}
        positionMarkers={positionMarkers}
        orderMarkers={orderMarkers}
      />

      <div className="space-y-4">
        <div
          data-testid="unified-orders-positions-panel"
          className="rounded border border-[#1c2638] bg-[#0a101b] p-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
            <div className="flex flex-wrap items-center gap-2.5">
              <div
                data-testid="orders-positions-sort-toggle"
                className="inline-flex rounded bg-[#0f1726] p-0.5 border border-[#1c2638] text-[10px] font-mono-tabular"
              >
                <button
                  type="button"
                  data-testid="sort-tab-date"
                  onClick={() => setPanelSort((prev) => (prev === "date" ? null : "date"))}
                  className={`px-2 py-0.5 rounded transition-colors ${
                    panelSort === "date"
                      ? "bg-amber-600 text-white font-semibold"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  Date
                </button>
                <button
                  type="button"
                  data-testid="sort-tab-usd"
                  onClick={() => setPanelSort((prev) => (prev === "usd" ? null : "usd"))}
                  className={`px-2 py-0.5 rounded transition-colors ${
                    panelSort === "usd"
                      ? "bg-amber-600 text-white font-semibold"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  $
                </button>
              </div>
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
                Resting Maker Orders & Open Positions ({unifiedOrders.length + unifiedPositions.length})
              </h3>
            </div>
            <div
              data-testid="orders-positions-switcher"
              className="inline-flex rounded bg-[#0f1726] p-0.5 border border-[#1c2638] text-[10px] font-mono-tabular"
            >
              <button
                type="button"
                data-testid="filter-tab-orders"
                onClick={() =>
                  setPanelFilter((prev) => (prev === "orders" ? "all" : "orders"))
                }
                className={`px-2 py-0.5 rounded transition-colors ${
                  panelFilter === "orders"
                    ? "bg-sky-600 text-white font-semibold"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Orders ({unifiedOrders.length})
              </button>
              <button
                type="button"
                data-testid="filter-tab-positions"
                onClick={() =>
                  setPanelFilter((prev) => (prev === "positions" ? "all" : "positions"))
                }
                className={`px-2 py-0.5 rounded transition-colors ${
                  panelFilter === "positions"
                    ? "bg-emerald-600 text-white font-semibold"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Positions ({unifiedPositions.length})
              </button>
            </div>
          </div>
          {(() => {
            const rawOrders = panelFilter === "positions" ? [] : [...unifiedOrders];
            const rawPositions = panelFilter === "orders" ? [] : [...unifiedPositions];
            if (panelSort === "date") {
              rawOrders.sort(
                (a, b) =>
                  a.targetDate.localeCompare(b.targetDate) ||
                  a.stationIcao.localeCompare(b.stationIcao),
              );
              rawPositions.sort(
                (a, b) =>
                  a.targetDate.localeCompare(b.targetDate) ||
                  a.stationIcao.localeCompare(b.stationIcao),
              );
            } else if (panelSort === "usd") {
              rawOrders.sort((a, b) => b.order.size_usd - a.order.size_usd);
              rawPositions.sort(
                (a, b) => b.position.cost_basis_usd - a.position.cost_basis_usd,
              );
            }
            const visibleOrders = rawOrders;
            const visiblePositions = rawPositions;
            if (visibleOrders.length === 0 && visiblePositions.length === 0) {
              const emptyText =
                panelFilter === "orders"
                  ? "No resting orders for this filter."
                  : panelFilter === "positions"
                    ? "No open positions for this filter."
                    : "No resting orders or open positions for this filter.";
              return <p className="text-xs text-slate-500">{emptyText}</p>;
            }
            return (
              <div className="space-y-1.5 max-h-56 overflow-y-auto pr-1 text-xs font-mono-tabular">
                {visibleOrders.map(
                  ({
                    order: o,
                    stationIcao,
                    city,
                    targetDate,
                    eventId,
                    bucketLabel,
                    outcomeSide,
                  }) => {
                    const isSelectedCity = eventId === xray.event.event_id;
                    const phaseLabel = o.phase === "INTRADAY_REPRICING" ? "INTRADAY" : "PREMARKET";
                    const dateLabel = formatTargetDate(targetDate);
                    return (
                      <button
                        key={o.order_id}
                        type="button"
                        data-testid={`unified-order-row-${o.order_id}`}
                        onClick={() => onSelectEvent?.(eventId)}
                        className={`w-full text-left flex items-center justify-between gap-2 px-2.5 py-1.5 rounded bg-[#0f1726] border transition-colors ${
                          isSelectedCity
                            ? "border-sky-700/70 bg-[#121e33]"
                            : "border-[#1c2638] hover:border-slate-600"
                        }`}
                      >
                        <span className="text-sky-300 truncate">
                          <span className="font-semibold">{stationIcao}</span>{" "}
                          <span className="text-slate-400">
                            {city} · {dateLabel}
                          </span>{" "}
                          • {bucketLabel} • ORDER {o.side} {outcomeSide} ({Number(o.size_shares.toFixed(2))}sh @{" "}
                          {fmtPrice(o.limit_price)})
                        </span>
                        <span className="flex items-center gap-3 shrink-0">
                          <span className="text-slate-200 font-semibold text-right min-w-[48px]">
                            ${o.size_usd.toFixed(2)}
                          </span>
                          <span className="min-w-[96px] flex justify-end">
                            <span
                              data-testid="order-phase-badge"
                              className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700"
                            >
                              {phaseLabel}
                            </span>
                          </span>
                        </span>
                      </button>
                    );
                  },
                )}
                {visiblePositions.map(
                  ({ position: p, stationIcao, city, targetDate, eventId, outcomeSide }) => {
                    const isSelectedCity = eventId === xray.event.event_id;
                    const dateLabel = formatTargetDate(targetDate);
                    const normalizedUpnl = normalizeZero(p.unrealized_pnl_usd);
                    const sidePrefix = outcomeSide === "NO" ? "NO " : "";
                    return (
                      <button
                        key={p.position_id}
                        type="button"
                        data-testid={`unified-position-row-${p.position_id}`}
                        onClick={() => onSelectEvent?.(eventId)}
                        className={`w-full text-left flex items-center justify-between gap-2 px-2.5 py-1.5 rounded bg-[#0f1726] border transition-colors ${
                          isSelectedCity
                            ? "border-emerald-700/70 bg-[#0f1f24]"
                            : "border-[#1c2638] hover:border-slate-600"
                        }`}
                      >
                        <span className="text-emerald-300 truncate">
                          <span className="font-semibold">{stationIcao}</span>{" "}
                          <span className="text-slate-400">
                            {city} · {dateLabel}
                          </span>{" "}
                          • POS {sidePrefix}{p.bucket_label} ({p.shares.toFixed(1)}sh @{" "}
                          {fmtPrice(p.avg_entry_price)})
                        </span>
                        <span className="flex items-center gap-3 shrink-0">
                          <span
                            data-testid={`position-stake-${p.position_id}`}
                            className="text-slate-200 font-semibold text-right min-w-[48px]"
                          >
                            ${p.cost_basis_usd.toFixed(2)}
                          </span>
                          <span
                            data-testid={`position-upnl-${p.position_id}`}
                            className={`text-right min-w-[96px] ${
                              normalizedUpnl >= 0 ? "text-emerald-400" : "text-rose-400"
                            }`}
                          >
                            uPnL {fmtSignedUsd(normalizedUpnl)}
                          </span>
                        </span>
                      </button>
                    );
                  },
                )}
              </div>
            );
          })()}
        </div>

        {(() => {
          const currentPairClosed =
            selectedModelVersion && selectedStrategyVersion
              ? closedPositions.filter(
                  (c) =>
                    c.model_version === selectedModelVersion &&
                    c.strategy_version === selectedStrategyVersion,
                )
              : closedPositions;
          const shownClosed = historyScope === "current" ? currentPairClosed : closedPositions;
          const wins = shownClosed.filter((c) => c.realized_pnl_usd > 1e-6).length;
          const losses = shownClosed.filter((c) => c.realized_pnl_usd < -1e-6).length;
          const totalRealized = normalizeZero(
            shownClosed.reduce((acc, item) => acc + item.realized_pnl_usd, 0),
          );
          return (
            <div className="rounded border border-[#1c2638] bg-[#0a101b] overflow-hidden">
              <button
                type="button"
                data-testid="closed-bets-history-btn"
                aria-expanded={isHistoryOpen}
                onClick={() => setIsHistoryOpen((prev) => !prev)}
                className="w-full flex items-center justify-between gap-3 hover:bg-[#111a2c] px-3.5 py-2.5 text-xs font-mono-tabular transition-colors"
              >
                <span className="flex items-center gap-2 text-slate-200 font-semibold uppercase tracking-wider text-[11px]">
                  <span className="text-slate-400 text-[10px]">
                    {isHistoryOpen ? "▾" : "▸"}
                  </span>
                  <span>История завершённых ставок</span>
                  <span className="px-1.5 py-0.5 rounded bg-slate-800 text-sky-300 border border-slate-700 text-[10px]">
                    {shownClosed.length}
                  </span>
                  {shownClosed.length > 0 && (
                    <span className="text-[10px] font-normal normal-case text-slate-400">
                      W:{wins} / L:{losses}
                    </span>
                  )}
                </span>
                <span
                  className={`text-xs font-semibold ${
                    totalRealized >= 0 ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  Realized {fmtSignedUsd(totalRealized)}
                </span>
              </button>

              {isHistoryOpen && (
                <div
                  data-testid="closed-bets-history-panel"
                  className="border-t border-[#1c2638] p-3 max-h-[560px] overflow-y-auto space-y-1.5 text-xs font-mono-tabular"
                >
                  {selectedModelVersion && selectedStrategyVersion && (
                    <div className="flex items-center justify-between gap-2 pb-1.5 border-b border-[#182132] text-[10px]">
                      <span className="text-slate-500">
                        Показываются закрытые (CLOSED) и рассчитанные по итогам дня (SETTLED) ставки
                      </span>
                      <div className="inline-flex rounded bg-[#0f1726] p-0.5 border border-[#1c2638] shrink-0">
                        <button
                          type="button"
                          data-testid="history-scope-all"
                          onClick={() => setHistoryScope("all")}
                          className={`px-2 py-0.5 rounded transition-colors ${
                            historyScope === "all"
                              ? "bg-sky-700 text-white font-semibold"
                              : "text-slate-400 hover:text-slate-200"
                          }`}
                        >
                          Все ({closedPositions.length})
                        </button>
                        <button
                          type="button"
                          data-testid="history-scope-current"
                          onClick={() => setHistoryScope("current")}
                          className={`px-2 py-0.5 rounded transition-colors ${
                            historyScope === "current"
                              ? "bg-sky-700 text-white font-semibold"
                              : "text-slate-400 hover:text-slate-200"
                          }`}
                        >
                          Текущая ({currentPairClosed.length})
                        </button>
                      </div>
                    </div>
                  )}
                  {shownClosed.length === 0 ? (
                    <p className="text-center text-slate-500 py-4">
                      Нет завершённых ставок для выбранного фильтра.
                    </p>
                  ) : (
                    shownClosed.map((item) => {
                      const dateLabel = item.local_date ? formatTargetDate(item.local_date) : "—";
                      const realized = normalizeZero(item.realized_pnl_usd);
                      const canSelect = Boolean(allXrays && allXrays[item.event_id]);
                      return (
                        <div
                          key={item.position_id}
                          data-testid={`closed-bet-row-${item.position_id}`}
                          onClick={() => {
                            if (canSelect) {
                              onSelectEvent?.(item.event_id);
                            }
                          }}
                          className={`flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded bg-[#0f1726] border border-[#1c2638] ${
                            canSelect ? "cursor-pointer hover:border-sky-700/70" : ""
                          }`}
                        >
                          <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
                            <span className="font-semibold text-slate-200">{item.station_icao}</span>
                            <span className="text-slate-400">
                              {item.city} · {dateLabel}
                            </span>
                            <span className="text-slate-300">• {item.bucket_label}</span>
                            <span className="text-slate-400">
                              ({fmtPrice(item.entry_price)} → {fmtPrice(item.exit_price)}
                              {item.stake_usd > 0 ? `, $${item.stake_usd.toFixed(2)}` : ""})
                            </span>
                            <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#0a101b] text-slate-400 border border-[#1c2638]">
                              <span className="text-sky-300/90">{item.model_version}</span>
                              {" · "}
                              <span className="text-amber-300/90">{item.strategy_version}</span>
                            </span>
                          </div>
                          <div className="flex items-center gap-2 shrink-0">
                            <span className="text-[10px] text-slate-500">
                              {formatMoscowHhMm(item.closed_at_utc)}
                            </span>
                            <span
                              className={`text-[10px] px-1.5 py-0.5 rounded border ${
                                item.status === "SETTLED"
                                  ? "bg-sky-950/60 text-sky-300 border-sky-800/70"
                                  : "bg-slate-800 text-slate-300 border-slate-700"
                              }`}
                            >
                              {item.status}
                            </span>
                            <span
                              className={`font-semibold min-w-[64px] text-right ${
                                realized >= 0 ? "text-emerald-400" : "text-rose-400"
                              }`}
                            >
                              {fmtSignedUsd(realized)}
                            </span>
                          </div>
                        </div>
                      );
                    })
                  )}
                </div>
              )}
            </div>
          );
        })()}

        <div className="rounded border border-[#1c2638] bg-[#0a101b] p-3">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-300 mb-2">
            Structured Decision Audit Log ({xray.audit_log.length})
          </h3>
          {xray.audit_log.length === 0 ? (
            <p className="text-xs text-slate-500">No strategy audit records for this filter.</p>
          ) : (
            <div className="space-y-2 max-h-44 overflow-y-auto pr-1">
              {xray.audit_log.map((entry) => (
                <div
                  key={entry.audit_id}
                  className="rounded bg-[#0f1726] border border-[#1c2638] px-2.5 py-2 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-1">
                    <span className="font-mono-tabular font-semibold text-amber-300">
                      {entry.decision}
                    </span>
                    <div className="flex flex-wrap gap-1">
                      {entry.reason_codes.map((code) => (
                        <span
                          key={code}
                          className="font-mono-tabular text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-sky-300 border border-slate-700"
                        >
                          {code}
                        </span>
                      ))}
                    </div>
                  </div>
                  <p className="text-[11px] text-slate-400 mt-1">{entry.explanation}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
