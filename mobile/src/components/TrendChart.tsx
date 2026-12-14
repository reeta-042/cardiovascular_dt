import React, { useId, useState } from 'react';
import { View } from 'react-native';
import Svg, { Circle, Defs, Line, LinearGradient, Path, Rect, Stop, Text as SvgText } from 'react-native-svg';
import { colors, fonts, spacing } from '../theme';
import { AppText } from './ui';

export interface BandPoint {
  label: string;
  mean?: number | null;
  min?: number | null;
  max?: number | null;
}

export function TrendBandChart({
  points,
  color = colors.primary,
  unit = 'mmHg',
  height = 210,
}: {
  points: BandPoint[];
  color?: string;
  unit?: string;
  height?: number;
}) {
  const [width, setWidth] = useState(0);
  const gradientId = 'trend-fill-' + useId().replace(/[^a-zA-Z0-9_-]/g, '');
  const usable = points
    .filter((p) => typeof p.mean === 'number' && Number.isFinite(p.mean))
    .map((p) => ({
      ...p,
      min: typeof p.min === 'number' && Number.isFinite(p.min) ? p.min : null,
      max: typeof p.max === 'number' && Number.isFinite(p.max) ? p.max : null,
    }));
  if (usable.length === 0) {
    return (
      <View style={{ height, width: '100%', alignItems: 'center', justifyContent: 'center' }}>
        <AppText variant="small" color={colors.muted}>
          No chart data for this period yet.
        </AppText>
      </View>
    );
  }

  const padding = { left: 38, right: 16, top: 18, bottom: 28 };
  const chartW = Math.max(0, width - padding.left - padding.right);
  const chartH = height - padding.top - padding.bottom;

  const allValues: number[] = [];
  usable.forEach((p) => {
    allValues.push(p.mean as number);
    if (p.min !== null && p.min !== undefined) allValues.push(p.min);
    if (p.max !== null && p.max !== undefined) allValues.push(p.max);
  });
  const rawMin = Math.min(...allValues);
  const rawMax = Math.max(...allValues);
  const span = Math.max(1, rawMax - rawMin);
  const min = rawMin - span * 0.14;
  const max = rawMax + span * 0.14;

  const xFor = (index: number) =>
    padding.left + (usable.length === 1 ? chartW / 2 : (index / (usable.length - 1)) * chartW);
  const yFor = (value: number) => padding.top + chartH - ((value - min) / (max - min)) * chartH;

  const meanPath = usable
    .map((p, i) => (i === 0 ? 'M' : 'L') + xFor(i) + ' ' + yFor(p.mean as number))
    .join(' ');
  const areaPath =
    meanPath +
    ' L ' +
    xFor(usable.length - 1) +
    ' ' +
    (padding.top + chartH) +
    ' L ' +
    xFor(0) +
    ' ' +
    (padding.top + chartH) +
    ' Z';

  const barWidth = usable.length > 1 ? Math.max(4, chartW / usable.length - 6) : 14;
  const last = usable[usable.length - 1];
  const lastX = xFor(usable.length - 1);
  const lastY = yFor(last.mean as number);

  return (
    <View
      accessible
      accessibilityRole="image"
      accessibilityLabel={chartDescription(usable, unit)}
      onLayout={(event) => setWidth(event.nativeEvent.layout.width)}
      style={{ height, width: '100%' }}
    >
      {width > 0 ? (
        <Svg width={width} height={height}>
          <Defs>
            <LinearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
              <Stop offset="0" stopColor={color} stopOpacity="0.22" />
              <Stop offset="0.75" stopColor={color} stopOpacity="0.03" />
              <Stop offset="1" stopColor={color} stopOpacity="0" />
            </LinearGradient>
          </Defs>
          {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
            const value = max - (max - min) * fraction;
            const y = padding.top + chartH * fraction;
            return (
              <React.Fragment key={String(fraction)}>
                <Line
                  x1={padding.left}
                  y1={y}
                  x2={width - padding.right}
                  y2={y}
                  stroke={colors.line}
                  strokeWidth={1}
                  strokeDasharray="2 5"
                />
                <SvgText
                  x={padding.left - 7}
                  y={y + 3}
                  fontSize={9}
                  fontFamily={fonts.medium}
                  fill={colors.mutedLight}
                  textAnchor="end"
                >
                  {String(Math.round(value))}
                </SvgText>
              </React.Fragment>
            );
          })}
          {usable.map((p, index) => {
            if (p.min === null || p.max === null) return null;
            const yTop = yFor(Math.max(p.min, p.max));
            const yBottom = yFor(Math.min(p.min, p.max));
            return (
              <Rect
                key={'band-' + index}
                x={xFor(index) - barWidth / 2}
                y={yTop}
                width={barWidth}
                height={Math.max(3, yBottom - yTop)}
                fill={color}
                opacity={0.1}
                rx={barWidth / 2}
              />
            );
          })}
          <Path d={areaPath} fill={'url(#' + gradientId + ')'} />
          <Path d={meanPath} stroke={color} strokeWidth={2.4} fill="none" strokeLinecap="round" strokeLinejoin="round" />
          <Circle cx={lastX} cy={lastY} r={9} fill={color} opacity={0.14} />
          <Circle cx={lastX} cy={lastY} r={4} fill={color} stroke={colors.surface} strokeWidth={2} />
          {usable.length > 0 ? (
            <SvgText
              x={padding.left}
              y={height - 8}
              fontSize={9}
              fontFamily={fonts.medium}
              fill={colors.mutedLight}
            >
              {shortLabel(usable[0].label)}
            </SvgText>
          ) : null}
          {usable.length > 1 ? (
            <SvgText
              x={width - padding.right}
              y={height - 8}
              fontSize={9}
              fontFamily={fonts.medium}
              fill={colors.mutedLight}
              textAnchor="end"
            >
              {shortLabel(usable[usable.length - 1].label)}
            </SvgText>
          ) : null}
        </Svg>
      ) : null}
      <View style={{ position: 'absolute', top: 0, right: 0 }}>
        <AppText variant="micro" color={colors.mutedLight}>
          {unit}
        </AppText>
      </View>
    </View>
  );
}

function chartDescription(points: BandPoint[], unit: string): string {
  if (!points.length) return 'No chart data.';
  const first = points[0];
  const last = points[points.length - 1];
  return `${points.length} observations plotted in ${unit}. First mean ${first.mean}; latest mean ${last.mean}.`;
}

function shortLabel(label: string): string {
  if (!label) return '';
  const parts = label.split(' ');
  if (parts.length > 1) return parts[1] || parts[0];
  return label;
}

export function Sparkline({ values, color = colors.ink }: { values: number[]; color?: string }) {
  const [width, setWidth] = useState(0);
  const usable = values.filter(Number.isFinite);
  if (usable.length < 2) return null;
  const min = Math.min(...usable);
  const max = Math.max(...usable);
  const range = max - min || 1;
  const path = usable
    .map((v, i) => {
      const x = (i / (usable.length - 1)) * width;
      const y = 28 - ((v - min) / range) * 24;
      return (i === 0 ? 'M' : 'L') + x + ' ' + y;
    })
    .join(' ');
  const lastX = width;
  const lastY = 28 - ((usable[usable.length - 1] - min) / range) * 24;
  return (
    <View onLayout={(e) => setWidth(e.nativeEvent.layout.width)} style={{ height: 30, width: '100%', marginTop: spacing.xs }}>
      {width > 0 ? (
        <Svg width={width} height={30}>
          <Path d={path} stroke={color} strokeWidth={2} fill="none" strokeLinecap="round" />
          <Circle cx={lastX} cy={lastY} r={2.6} fill={color} />
        </Svg>
      ) : null}
    </View>
  );
}
