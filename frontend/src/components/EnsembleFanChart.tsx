"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  formatHhMmInZone,
  formatIsoDateInZone,
  formatShortDateTimeInZone,
} from "@/lib/time";
import type { EnsembleFanSeries } from "@/types/terminal";

export interface PositionEntryMarker {
  positionId: string;
  bucketLabel: string;
  openedAtUtc: string;
  entryPrice: number;
  shares: number;
  costBasisUsd: number;
}

export interface OrderMarker {
  orderId: string;
  bucketLabel: string;
  side: string;
  outcomeSide: string;
  limitPrice: number;
  sizeUsd: number;
}

interface EnsembleFanChartProps {
  fan: EnsembleFanSeries;
  stationTimezone?: string;
  eventLocalDate?: string;
  polarity?: "HIGHEST" | "LOWEST";
  marketMean?: number | null;
  serverTimeUtc?: string;
  nowMs?: number;
  latestMetarTempInUnit?: number | null;
  positionMarkers?: PositionEntryMarker[];
  orderMarkers?: OrderMarker[];
}

function clientToSvgCoords(
  svg: SVGSVGElement,
  clientX: number,
  clientY: number,
  vbWidth: number,
  vbHeight: number,
): { x: number; y: number } | null {
  if (typeof svg.createSVGPoint === "function" && typeof svg.getScreenCTM === "function") {
    const ctm = svg.getScreenCTM();
    if (ctm) {
      const pt = svg.createSVGPoint();
      pt.x = clientX;
      pt.y = clientY;
      const transformed = pt.matrixTransform(ctm.inverse());
      return { x: transformed.x, y: transformed.y };
    }
  }
  const rect = svg.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const scale = Math.min(rect.width / vbWidth, rect.height / vbHeight);
  const renderedW = vbWidth * scale;
  const renderedH = vbHeight * scale;
  const offsetX = (rect.width - renderedW) / 2;
  const offsetY = (rect.height - renderedH) / 2;
  return {
    x: (clientX - rect.left - offsetX) / scale,
    y: (clientY - rect.top - offsetY) / scale,
  };
}

function parseBucketTargetTemp(label: string): number | null {
  const rangeMatch = label.match(/(-?\d+(?:\.\d+)?)\s*[-–]\s*(-?\d+(?:\.\d+)?)/);
  if (rangeMatch) {
    const lo = Number(rangeMatch[1]);
    const hi = Number(rangeMatch[2]);
    if (Number.isFinite(lo) && Number.isFinite(hi)) {
      return (lo + hi) / 2;
    }
  }
  const singleMatch = label.match(/-?\d+(?:\.\d+)?/);
  if (singleMatch) {
    const val = Number(singleMatch[0]);
    if (Number.isFinite(val)) return val;
  }
  return null;
}

function interpolateSeriesAt(timesMs: number[], values: number[], targetMs: number): number {
  const n = timesMs.length;
  if (n === 0) return 0;
  if (n === 1 || targetMs <= timesMs[0]) return values[0];
  if (targetMs >= timesMs[n - 1]) return values[n - 1];
  for (let i = 0; i < n - 1; i++) {
    const t0 = timesMs[i];
    const t1 = timesMs[i + 1];
    if (targetMs >= t0 && targetMs <= t1) {
      const span = t1 - t0;
      if (span <= 0) return values[i];
      const alpha = (targetMs - t0) / span;
      return values[i] + alpha * (values[i + 1] - values[i]);
    }
  }
  return values[n - 1];
}

export function EnsembleFanChart({
  fan,
  stationTimezone,
  eventLocalDate,
  polarity = "HIGHEST",
  marketMean = null,
  serverTimeUtc,
  nowMs: controlledNowMs,
  latestMetarTempInUnit = null,
  positionMarkers = [],
  orderMarkers = [],
}: EnsembleFanChartProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [hoverPoint, setHoverPoint] = useState<{ x: number; y: number } | null>(null);
  const [internalNowMs, setInternalNowMs] = useState<number>(() =>
    serverTimeUtc ? new Date(serverTimeUtc).getTime() : Date.now(),
  );

  useEffect(() => {
    if (controlledNowMs !== undefined) return;
    const baseMs = serverTimeUtc ? new Date(serverTimeUtc).getTime() : Date.now();
    const mountWallMs = Date.now();
    setInternalNowMs(baseMs);
    const interval = setInterval(() => {
      setInternalNowMs(baseMs + (Date.now() - mountWallMs));
    }, 1_000);
    return () => clearInterval(interval);
  }, [controlledNowMs, serverTimeUtc]);

  const nowMs = controlledNowMs ?? internalNowMs;

  const n = fan.timestamps.length;
  if (n === 0 || fan.p10.length !== n || fan.p50.length !== n || fan.p90.length !== n) {
    return (
      <div className="h-44 flex items-center justify-center text-xs text-slate-500 border border-[#1c2638] rounded bg-[#0a101b]">
        Ensemble distribution trajectory unavailable
      </div>
    );
  }

  const width = 560;
  const height = 180;
  const padL = 44;
  const padR = 16;
  const padT = 16;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const timesMs = fan.timestamps.map((t) => new Date(t).getTime());
  const minTime = timesMs[0];
  const maxTime = timesMs[n - 1];
  const spanTime = Math.max(1, maxTime - minTime);

  // Do not plot today's live NOW/METAR dot on tomorrow's future day (no METAR yet) or expired past days
  const isFutureChart = nowMs < minTime && fan.metar_points.length === 0;
  const isPastChart = nowMs > maxTime + 3_600_000;
  const showNowIndicator = !isFutureChart && !isPastChart;

  const currentTemp = showNowIndicator
    ? fan.metar_points.length > 0
      ? fan.metar_points[fan.metar_points.length - 1].temp_c
      : latestMetarTempInUnit !== null && latestMetarTempInUnit !== undefined
        ? latestMetarTempInUnit
        : interpolateSeriesAt(timesMs, fan.p50, nowMs)
    : null;

  const adjustedP10 =
    fan.adjusted_p10 && fan.adjusted_p10.length === n ? fan.adjusted_p10 : null;
  const adjustedP50 =
    fan.adjusted_p50 && fan.adjusted_p50.length === n ? fan.adjusted_p50 : null;
  const adjustedP90 =
    fan.adjusted_p90 && fan.adjusted_p90.length === n ? fan.adjusted_p90 : null;

  const adjustedVals = [
    ...(adjustedP10 ?? []),
    ...(adjustedP50 ?? []),
    ...(adjustedP90 ?? []),
  ].filter((v): v is number => v !== null && v !== undefined && Number.isFinite(v));

  const metarTimesMs = fan.metar_points.map((pt) => new Date(pt.observed_at_utc).getTime());
  const parsedMarkers = positionMarkers
    .map((marker) => {
      const openedMs = new Date(marker.openedAtUtc).getTime();
      if (Number.isNaN(openedMs)) return null;
      const isPremarket = openedMs < minTime;
      // Anchor pink dot vertically at the position's target Bucket temperature (e.g. 6°C, 31°C, 58.5°F)
      let targetTemp = parseBucketTargetTemp(marker.bucketLabel);
      if (targetTemp === null) {
        for (let i = metarTimesMs.length - 1; i >= 0; i--) {
          if (metarTimesMs[i] <= openedMs) {
            targetTemp = fan.metar_points[i].temp_c;
            break;
          }
        }
      }
      if (targetTemp === null) {
        targetTemp = interpolateSeriesAt(
          timesMs,
          fan.p50,
          Math.max(minTime, Math.min(maxTime, openedMs)),
        );
      }
      return {
        ...marker,
        openedMs,
        isPremarket,
        targetTemp,
      };
    })
    .filter((m): m is NonNullable<typeof m> => m !== null);

  const parsedOrderMarkers = orderMarkers
    .map((order) => {
      const targetTemp = parseBucketTargetTemp(order.bucketLabel);
      if (targetTemp === null) return null;
      return {
        ...order,
        targetTemp,
      };
    })
    .filter((o): o is NonNullable<typeof o> => o !== null);

  const wn3Mean =
    typeof fan.wn3_mean === "number" && Number.isFinite(fan.wn3_mean)
      ? fan.wn3_mean
      : null;
  const wn3P10 =
    typeof fan.wn3_p10 === "number" && Number.isFinite(fan.wn3_p10)
      ? fan.wn3_p10
      : null;
  const wn3P90 =
    typeof fan.wn3_p90 === "number" && Number.isFinite(fan.wn3_p90)
      ? fan.wn3_p90
      : null;
  const resolvedMarketMean =
    typeof marketMean === "number" && Number.isFinite(marketMean)
      ? marketMean
      : typeof fan.market_mean === "number" && Number.isFinite(fan.market_mean)
        ? fan.market_mean
        : null;
  const wn3RiskBound =
    polarity === "LOWEST"
      ? (wn3P10 ?? wn3Mean)
      : (wn3P90 ?? wn3Mean);
  const wn3RiskLabel =
    polarity === "LOWEST"
      ? wn3P10 !== null
        ? "WN3 p10"
        : "WN3"
      : wn3P90 !== null
        ? "WN3 p90"
        : "WN3";

  const allVals = [
    ...fan.p10,
    ...fan.p90,
    ...adjustedVals,
    ...fan.metar_points.map((m) => m.temp_c),
    ...parsedMarkers.map((m) => m.targetTemp),
    ...parsedOrderMarkers.map((m) => m.targetTemp),
    ...(currentTemp !== null ? [currentTemp] : []),
    ...(wn3Mean !== null ? [wn3Mean] : []),
    ...(wn3P10 !== null ? [wn3P10] : []),
    ...(wn3P90 !== null ? [wn3P90] : []),
  ];
  const minT = Math.floor(Math.min(...allVals) - 1);
  const maxT = Math.ceil(Math.max(...allVals) + 1);
  const spanT = Math.max(1, maxT - minT);

  const xForIdx = (i: number) =>
    n === 1 ? padL + plotW / 2 : padL + (i / (n - 1)) * plotW;
  const xForMs = (ms: number) =>
    padL + Math.max(0, Math.min(1, (ms - minTime) / spanTime)) * plotW;
  const yForVal = (v: number) => padT + (1 - (v - minT) / spanT) * plotH;

  const bandPathParts: string[] = [];
  for (let i = 0; i < n; i++) {
    bandPathParts.push(`${i === 0 ? "M" : "L"}${xForIdx(i).toFixed(1)},${yForVal(fan.p90[i]).toFixed(1)}`);
  }
  for (let i = n - 1; i >= 0; i--) {
    bandPathParts.push(`L${xForIdx(i).toFixed(1)},${yForVal(fan.p10[i]).toFixed(1)}`);
  }
  bandPathParts.push("Z");

  const p50Path = fan.p50
    .map((val, i) => `${i === 0 ? "M" : "L"}${xForIdx(i).toFixed(1)},${yForVal(val).toFixed(1)}`)
    .join(" ");

  const adjustedIndices = adjustedP50
    ? adjustedP50
        .map((val, idx) => (val !== null && val !== undefined ? idx : -1))
        .filter((idx) => idx >= 0)
    : [];

  const adjustedP50Path =
    adjustedP50 && adjustedIndices.length >= 2
      ? adjustedIndices
          .map(
            (idx, pos) =>
              `${pos === 0 ? "M" : "L"}${xForIdx(idx).toFixed(1)},${yForVal(
                adjustedP50[idx] as number,
              ).toFixed(1)}`,
          )
          .join(" ")
      : null;

  const adjustedBandPath =
    adjustedP10 && adjustedP90 && adjustedIndices.length >= 2
      ? (() => {
          const valid = adjustedIndices.filter(
            (idx) =>
              adjustedP10[idx] !== null &&
              adjustedP10[idx] !== undefined &&
              adjustedP90[idx] !== null &&
              adjustedP90[idx] !== undefined,
          );
          if (valid.length < 2) return null;
          const parts: string[] = [];
          for (let k = 0; k < valid.length; k++) {
            const idx = valid[k];
            parts.push(
              `${k === 0 ? "M" : "L"}${xForIdx(idx).toFixed(1)},${yForVal(
                adjustedP90[idx] as number,
              ).toFixed(1)}`,
            );
          }
          for (let k = valid.length - 1; k >= 0; k--) {
            const idx = valid[k];
            parts.push(
              `L${xForIdx(idx).toFixed(1)},${yForVal(adjustedP10[idx] as number).toFixed(1)}`,
            );
          }
          parts.push("Z");
          return parts.join(" ");
        })()
      : null;

  const yTicks = Array.from(new Set([minT, Math.round((minT + maxT) / 2), maxT]));
  const majorSet = new Set(yTicks);
  const degreeStep = spanT > 40 ? Math.ceil(spanT / 30) : 1;
  const minorTicks: number[] = [];
  for (let deg = minT + degreeStep; deg < maxT; deg += degreeStep) {
    if (!majorSet.has(deg)) {
      minorTicks.push(deg);
    }
  }

  const tz = stationTimezone || "UTC";
  const xTickIndices = Array.from(new Set([0, Math.floor(n / 2), n - 1]));
  const xNow = xForMs(nowMs);
  const yNow = currentTemp !== null ? yForVal(currentTemp) : null;
  const currentTimeLabel = formatHhMmInZone(new Date(nowMs), tz);
  const currentTempLabel = currentTemp !== null ? `${currentTemp.toFixed(1)}°${fan.unit}` : null;
  const timeLabelX = Math.max(padL, Math.min(width - padR, xNow));

  const metarTemps = fan.metar_points.map((pt) => pt.temp_c);
  const dayMinTemp = metarTemps.length > 0 ? Math.min(...metarTemps) : null;
  const dayMaxTemp = metarTemps.length > 0 ? Math.max(...metarTemps) : null;

  const chartLocalDate = eventLocalDate || formatIsoDateInZone(new Date(minTime), tz);
  const resolvedMarkers = parsedMarkers.map((marker) => {
    const isSameChartDay = formatIsoDateInZone(marker.openedAtUtc, tz) === chartLocalDate;
    const cx = xForMs(marker.openedMs);
    const cy = yForVal(marker.targetTemp);
    return {
      ...marker,
      isSameChartDay,
      cx,
      cy,
      tempLabel: `${marker.targetTemp.toFixed(1)}°${fan.unit}`,
      timeLabel: formatHhMmInZone(marker.openedAtUtc, tz),
      openedDateTimeLabel: formatShortDateTimeInZone(marker.openedAtUtc, tz),
      timeLabelX: Math.max(padL, Math.min(width - padR, cx)),
    };
  });

  const resolvedOrderMarkers = parsedOrderMarkers.map((order) => {
    const cy = yForVal(order.targetTemp);
    return {
      ...order,
      cy,
      tempLabel: `${order.targetTemp.toFixed(1)}°${fan.unit}`,
    };
  });

  const activeTimeLabelXs: number[] = [
    ...resolvedMarkers.filter((m) => m.isSameChartDay).map((m) => m.timeLabelX),
    ...(showNowIndicator ? [timeLabelX] : []),
  ];

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    if (!svg) return;
    const coords = clientToSvgCoords(svg, e.clientX, e.clientY, width, height);
    if (
      !coords ||
      coords.x < padL ||
      coords.x > width - padR ||
      coords.y < padT ||
      coords.y > height - padB
    ) {
      setHoverPoint(null);
      return;
    }
    setHoverPoint(coords);
  };

  const handleMouseLeave = () => {
    setHoverPoint(null);
  };

  const hoverCrosshair = hoverPoint
    ? (() => {
        const ratioX = Math.max(0, Math.min(1, (hoverPoint.x - padL) / plotW));
        const ratioY = Math.max(0, Math.min(1, (hoverPoint.y - padT) / plotH));
        const hoverMs = minTime + ratioX * spanTime;
        const hoverTemp = maxT - ratioY * spanT;
        return {
          x: hoverPoint.x,
          y: hoverPoint.y,
          timeLabel: formatHhMmInZone(new Date(hoverMs), tz),
          tempLabel: `${hoverTemp.toFixed(1)}°${fan.unit}`,
          timeLabelX: Math.max(padL + 16, Math.min(width - padR - 16, hoverPoint.x)),
        };
      })()
    : null;

  return (
    <div className="relative rounded border border-[#1c2638] bg-[#0a101b] p-3">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            Ensemble Distribution Fan (P10–P90) + Routine METAR
          </span>
          <div
            data-testid="ensemble-day-extremes"
            className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono-tabular"
          >
            <span className="inline-block whitespace-nowrap px-1.5 py-0.5 rounded bg-cyan-950/50 text-cyan-300 border border-cyan-800/60">
              MIN {dayMinTemp !== null ? `${dayMinTemp.toFixed(1)}°${fan.unit}` : "—"}
            </span>
            <span className="inline-block whitespace-nowrap px-1.5 py-0.5 rounded bg-amber-950/50 text-amber-300 border border-amber-800/60">
              MAX {dayMaxTemp !== null ? `${dayMaxTemp.toFixed(1)}°${fan.unit}` : "—"}
            </span>
            {wn3Mean !== null && (
              <span
                data-testid="ensemble-wn3-chip"
                title="WeatherNext 3 daily extreme forecast (mean and P10–P90)"
                className="inline-block whitespace-nowrap px-1.5 py-0.5 rounded bg-violet-950/50 text-violet-300 border border-violet-700/60"
              >
                WN3 {wn3Mean.toFixed(1)}°{fan.unit}
                {wn3P10 !== null && wn3P90 !== null
                  ? ` (${wn3P10.toFixed(1)}–${wn3P90.toFixed(1)})`
                  : ""}
              </span>
            )}
            {resolvedMarketMean !== null && (
              <span
                data-testid="ensemble-mkt-chip"
                title="Polymarket orderbook implied mean temperature"
                className="inline-block whitespace-nowrap px-1.5 py-0.5 rounded bg-indigo-950/50 text-indigo-300 border border-indigo-700/60"
              >
                MKT {resolvedMarketMean.toFixed(1)}°{fan.unit}
              </span>
            )}
          </div>
        </div>
        <div className="flex items-center gap-3 text-[10px] font-mono-tabular text-slate-400">
          <span className="flex items-center gap-1">
            <span className="inline-block w-2.5 h-2 bg-sky-500/30 border border-sky-400/50 rounded-sm" />
            P10–P90
          </span>
          <span className="flex items-center gap-1">
            <span className="inline-block w-2.5 h-0.5 bg-sky-400" />
            P50
          </span>
          {adjustedP50Path && (
            <span
              data-testid="ensemble-intraday-adjusted-legend"
              className="flex items-center gap-1 text-sky-200/70"
            >
              <span className="inline-block w-3 h-0 border-t border-dashed border-sky-200/70" />
              METAR Adj
            </span>
          )}
          <span className="flex items-center gap-1">
            <span className="inline-block w-2 h-2 rounded-full bg-emerald-400" />
            METAR
          </span>
          {wn3Mean !== null && (
            <span
              data-testid="ensemble-wn3-legend"
              className="flex items-center gap-1 text-violet-300"
            >
              <span className="inline-block w-3 h-0 border-t border-dotted border-violet-400" />
              {wn3RiskLabel}
            </span>
          )}
          {resolvedOrderMarkers.length > 0 && (
            <span
              data-testid="ensemble-order-legend"
              className="flex items-center gap-1 text-sky-300"
            >
              <span className="inline-block w-3 h-0 border-t border-dashed border-sky-400" />
              ORDER
            </span>
          )}
          {resolvedMarkers.length > 0 && (
            <span
              data-testid="ensemble-entry-legend"
              className="flex items-center gap-1 text-pink-300"
            >
              <span className="inline-block w-2 h-2 rounded-full bg-pink-400" />
              ENTRY
            </span>
          )}
          {showNowIndicator && (
            <span className="flex items-center gap-1">
              <span className="inline-flex items-center justify-center w-2 h-2.5">
                <span className="inline-block w-0.5 h-2.5 bg-yellow-400 relative">
                  <span className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 w-1.5 h-1.5 rounded-full bg-yellow-400" />
                </span>
              </span>
              NOW
            </span>
          )}
        </div>
      </div>

      <svg
        ref={svgRef}
        data-testid="ensemble-fan-svg"
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-44 overflow-visible select-none"
        style={hoverCrosshair ? { cursor: "none" } : undefined}
        onMouseMove={handleMouseMove}
        onMouseLeave={handleMouseLeave}
        role="img"
        aria-label="Ensemble distribution P10 P50 P90 fan chart with METAR points"
      >
        {minorTicks.map((deg) => {
          const y = yForVal(deg);
          return (
            <g key={`minor-${deg}`}>
              <line
                data-testid="ensemble-minor-degree-line"
                x1={padL}
                x2={width - padR}
                y1={y}
                y2={y}
                stroke="#94a3b8"
                strokeOpacity={0.09}
                strokeWidth={0.75}
                strokeDasharray="2 4"
              />
              <line
                x1={padL - 3}
                x2={padL}
                y1={y}
                y2={y}
                stroke="#94a3b8"
                strokeOpacity={0.22}
                strokeWidth={0.75}
              />
            </g>
          );
        })}

        {yTicks.map((tick) => {
          const y = yForVal(tick);
          return (
            <g key={tick}>
              <line
                x1={padL}
                x2={width - padR}
                y1={y}
                y2={y}
                stroke="#1c2638"
                strokeDasharray="3 3"
              />
              <text
                x={padL - 6}
                y={y + 3}
                textAnchor="end"
                className="fill-slate-500 text-[10px] font-mono-tabular"
              >
                {tick}°{fan.unit}
              </text>
            </g>
          );
        })}

        <path d={bandPathParts.join(" ")} fill="rgba(56, 189, 248, 0.18)" />
        {adjustedBandPath && (
          <path
            data-testid="ensemble-intraday-adjusted-band"
            d={adjustedBandPath}
            fill="rgba(186, 230, 253, 0.09)"
          />
        )}
        <path d={p50Path} fill="none" stroke="#38bdf8" strokeWidth={2} />
        {adjustedP50Path && (
          <path
            data-testid="ensemble-intraday-adjusted-p50"
            d={adjustedP50Path}
            fill="none"
            stroke="#bae6fd"
            strokeOpacity={0.62}
            strokeWidth={1.6}
            strokeDasharray="4 3"
          />
        )}

        {fan.metar_points.map((pt, idx) => {
          const cx = xForMs(new Date(pt.observed_at_utc).getTime());
          const cy = yForVal(pt.temp_c);
          return (
            <g key={`${pt.observed_at_utc}-${idx}`}>
              <circle cx={cx} cy={cy} r={4} fill="#34d399" stroke="#070b12" strokeWidth={1.5} />
              <text
                x={cx}
                y={cy - 7}
                textAnchor="middle"
                className="fill-emerald-300 text-[9px] font-mono-tabular"
              >
                {pt.temp_c.toFixed(1)}°
              </text>
            </g>
          );
        })}

        {xTickIndices.map((idx) => {
          const label = formatHhMmInZone(fan.timestamps[idx], tz);
          const tx = xForIdx(idx);
          const collides = activeTimeLabelXs.some((ax) => Math.abs(ax - tx) < 34);
          return (
            <text
              key={`${idx}-${label}`}
              x={tx}
              y={height - 6}
              textAnchor="middle"
              opacity={collides ? 0 : 1}
              className="fill-slate-500 text-[10px] font-mono-tabular"
            >
              {label}
            </text>
          );
        })}

        {wn3RiskBound !== null && (
          <g data-testid="ensemble-wn3-overlay">
            <line
              data-testid="ensemble-wn3-bound-line"
              x1={padL}
              x2={width - padR}
              y1={yForVal(wn3RiskBound)}
              y2={yForVal(wn3RiskBound)}
              stroke="#a78bfa"
              strokeWidth={1}
              strokeOpacity={0.55}
              strokeDasharray="2 4"
            />
            <text
              data-testid="ensemble-wn3-bound-label"
              x={width - padR - 2}
              y={yForVal(wn3RiskBound) - 3}
              textAnchor="end"
              className="fill-violet-300/80 text-[8.5px] font-mono-tabular"
            >
              {wn3RiskLabel} {wn3RiskBound.toFixed(1)}°
            </text>
            {wn3Mean !== null && wn3P10 !== null && wn3P90 !== null && (
              <g data-testid="ensemble-wn3-range-bar">
                <line
                  x1={width - padR + 5}
                  x2={width - padR + 5}
                  y1={yForVal(wn3P90)}
                  y2={yForVal(wn3P10)}
                  stroke="#a78bfa"
                  strokeWidth={1.5}
                  strokeOpacity={0.75}
                />
                <line
                  x1={width - padR + 2.5}
                  x2={width - padR + 7.5}
                  y1={yForVal(wn3P90)}
                  y2={yForVal(wn3P90)}
                  stroke="#a78bfa"
                  strokeWidth={1.2}
                />
                <line
                  x1={width - padR + 2.5}
                  x2={width - padR + 7.5}
                  y1={yForVal(wn3P10)}
                  y2={yForVal(wn3P10)}
                  stroke="#a78bfa"
                  strokeWidth={1.2}
                />
                <circle
                  cx={width - padR + 5}
                  cy={yForVal(wn3Mean)}
                  r={2.4}
                  fill="#c4b5fd"
                  stroke="#0a101b"
                  strokeWidth={0.8}
                />
              </g>
            )}
          </g>
        )}

        {resolvedOrderMarkers.map((m) => (
          <g key={`order-${m.orderId}`} data-testid={`ensemble-order-marker-${m.orderId}`}>
            <line
              data-testid={`ensemble-order-line-${m.orderId}`}
              x1={padL}
              x2={width - padR}
              y1={m.cy}
              y2={m.cy}
              stroke="#38bdf8"
              strokeWidth={1}
              strokeOpacity={0.75}
              strokeDasharray="3 3"
            />
            <rect
              x={2}
              y={m.cy - 6.5}
              width={padL - 5}
              height={13}
              rx={2}
              fill="#0a101b"
            />
            <text
              data-testid={`ensemble-order-temp-${m.orderId}`}
              x={padL - 6}
              y={m.cy + 3}
              textAnchor="end"
              className="fill-sky-400 text-[10px] font-semibold font-mono-tabular"
            >
              {m.tempLabel}
            </text>
          </g>
        ))}

        {resolvedMarkers.map((m) => (
          <g key={`entry-${m.positionId}`} data-testid={`ensemble-position-marker-${m.positionId}`}>
            <line
              data-testid={`ensemble-position-line-${m.positionId}`}
              x1={padL}
              x2={width - padR}
              y1={m.cy}
              y2={m.cy}
              stroke="#f472b6"
              strokeWidth={1}
              strokeOpacity={0.6}
              strokeDasharray="3 3"
            />
            {m.isSameChartDay && (
              <>
                <line
                  data-testid={`ensemble-position-dropline-${m.positionId}`}
                  x1={m.cx}
                  x2={m.cx}
                  y1={m.cy}
                  y2={height - padB}
                  stroke="#f472b6"
                  strokeWidth={1}
                  strokeOpacity={0.65}
                  strokeDasharray="2 3"
                />
                <circle cx={m.cx} cy={m.cy} r={6.5} fill="#f472b6" fillOpacity={0.2} />
                <circle
                  data-testid={`ensemble-position-dot-${m.positionId}`}
                  cx={m.cx}
                  cy={m.cy}
                  r={3.6}
                  fill="#f472b6"
                  stroke="#070b12"
                  strokeWidth={1.2}
                />
                <rect
                  x={m.timeLabelX - 19}
                  y={height - 16}
                  width={38}
                  height={13}
                  rx={2}
                  fill="#0a101b"
                />
                <text
                  data-testid={`ensemble-position-time-${m.positionId}`}
                  x={m.timeLabelX}
                  y={height - 6}
                  textAnchor="middle"
                  className="fill-pink-400 text-[10px] font-semibold font-mono-tabular"
                >
                  {m.timeLabel}
                </text>
              </>
            )}
            <rect
              x={2}
              y={m.cy - 6.5}
              width={padL - 5}
              height={13}
              rx={2}
              fill="#0a101b"
            />
            <text
              data-testid={`ensemble-position-temp-${m.positionId}`}
              x={padL - 6}
              y={m.cy + 3}
              textAnchor="end"
              className="fill-pink-400 text-[10px] font-semibold font-mono-tabular"
            >
              {m.tempLabel}
            </text>
          </g>
        ))}

        {showNowIndicator && yNow !== null && currentTempLabel !== null && (
          <g data-testid="ensemble-now-indicator">
            <line
              x1={padL}
              x2={xNow}
              y1={yNow}
              y2={yNow}
              stroke="#facc15"
              strokeWidth={0.85}
              strokeOpacity={0.5}
              strokeDasharray="2 3"
            />
            <line
              x1={xNow}
              x2={xNow}
              y1={padT}
              y2={height - padB}
              stroke="#facc15"
              strokeWidth={1}
              strokeOpacity={0.85}
            />
            <circle
              data-testid="ensemble-now-dot"
              cx={xNow}
              cy={yNow}
              r={3.2}
              fill="#facc15"
              stroke="#070b12"
              strokeWidth={1.2}
            />
            <rect
              x={2}
              y={yNow - 6.5}
              width={padL - 5}
              height={13}
              rx={2}
              fill="#0a101b"
            />
            <text
              data-testid="ensemble-now-temp-label"
              x={padL - 6}
              y={yNow + 3}
              textAnchor="end"
              className="fill-yellow-400 text-[10px] font-semibold font-mono-tabular"
            >
              {currentTempLabel}
            </text>
            <rect
              x={timeLabelX - 19}
              y={height - 16}
              width={38}
              height={13}
              rx={2}
              fill="#0a101b"
            />
            <text
              data-testid="ensemble-now-time-label"
              x={timeLabelX}
              y={height - 6}
              textAnchor="middle"
              className="fill-yellow-400 text-[10px] font-semibold font-mono-tabular"
            >
              {currentTimeLabel}
            </text>
          </g>
        )}

        {hoverCrosshair && (
          <g data-testid="ensemble-hover-crosshair" className="pointer-events-none">
            <line
              data-testid="ensemble-hover-temp-line"
              x1={padL}
              x2={width - padR}
              y1={hoverCrosshair.y}
              y2={hoverCrosshair.y}
              stroke="#cbd5e1"
              strokeWidth={0.75}
              strokeOpacity={0.65}
              strokeDasharray="2 3"
            />
            <line
              data-testid="ensemble-hover-time-line"
              x1={hoverCrosshair.x}
              x2={hoverCrosshair.x}
              y1={padT}
              y2={height - padB}
              stroke="#cbd5e1"
              strokeWidth={0.75}
              strokeOpacity={0.65}
              strokeDasharray="2 3"
            />
            <circle
              data-testid="ensemble-hover-dot"
              cx={hoverCrosshair.x}
              cy={hoverCrosshair.y}
              r={2.8}
              fill="#e2e8f0"
              stroke="#070b12"
              strokeWidth={1}
            />
            <rect
              x={2}
              y={hoverCrosshair.y - 6.5}
              width={padL - 5}
              height={13}
              rx={2}
              fill="#0f172a"
              stroke="#475569"
              strokeWidth={0.6}
            />
            <text
              data-testid="ensemble-hover-temp-label"
              x={padL - 6}
              y={hoverCrosshair.y + 3}
              textAnchor="end"
              className="fill-slate-200 text-[10px] font-semibold font-mono-tabular"
            >
              {hoverCrosshair.tempLabel}
            </text>
            <rect
              x={hoverCrosshair.timeLabelX - 17}
              y={height - 16}
              width={34}
              height={13}
              rx={2}
              fill="#0f172a"
              stroke="#475569"
              strokeWidth={0.6}
            />
            <text
              data-testid="ensemble-hover-time-label"
              x={hoverCrosshair.timeLabelX}
              y={height - 6}
              textAnchor="middle"
              className="fill-slate-200 text-[10px] font-semibold font-mono-tabular"
            >
              {hoverCrosshair.timeLabel}
            </text>
          </g>
        )}
      </svg>
      {resolvedMarkers.length > 0 && (
        <div
          data-testid="ensemble-opened-footer"
          className="pointer-events-none absolute left-3 bottom-2.5 flex flex-col gap-0.5 text-[10px] font-mono-tabular text-pink-400/90"
        >
          {resolvedMarkers.map((m) => (
            <span key={`opened-${m.positionId}`} data-testid={`ensemble-opened-at-${m.positionId}`}>
              {resolvedMarkers.length > 1
                ? `Opened ${m.bucketLabel} · ${m.openedDateTimeLabel}`
                : `Opened ${m.openedDateTimeLabel}`}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
