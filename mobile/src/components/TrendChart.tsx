import React, { useState } from 'react';
import { View } from 'react-native';
import Svg, { Circle, Line, Path, Rect, Text as SvgText } from 'react-native-svg';
import { colors, spacing } from '../theme';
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
  height = 190,
}: {
  points: BandPoint[];
  color?: string;
  unit?: string;
  height?: number;
}) {
  const [width, setWidth] = useState(0);
  const usable = points.filter((p) => p.mean !== null && p.mean !== undefined);
  if (usable.length === 0) {
    return (
      <View style={{ height, alignItems: 'center', justifyContent: 'center' }}>
        <AppText variant="small" color={colors.muted}>
          No chart data for this period yet.
        </AppText>
      </View>
    );
  }

  const padding = { left: 34, right: 10, top: 14, bottom: 24 };
  const chartW = Math.max(0, width - padding.left - padding.right);
  const chartH = height - padding.top - padding.bottom;

  const allValues: number[] = [];
  usable.forEach((p) => {
    if (p.mean !== null && p.mean !== undefined) allValues.push(p.mean);
    if (p.min !== null && p.min !== undefined) allValues.push(p.min);
    if (p.max !== null && p.max !== undefined) allValues.push(p.max);
  });
  const rawMin = Math.min(...allValues);
  const rawMax = Math.max(...allValues);
  const span = Math.max(1, rawMax - rawMin);
  const min = rawMin - span * 0.12;
  const max = rawMax + span * 0.12;

  const xFor = (index: number) =>
    padding.left + (usable.length === 1 ? chartW / 2 : (index / (usable.length - 1)) * chartW);
  const yFor = (value: number) => padding.top + chartH - ((value - min) / (max - min)) * chartH;

  const meanPath = usable
    .map((p, i) => (i === 0 ? 'M' : 'L') + xFor(i) + ' ' + yFor(p.mean as number))
    .join(' ');

  const barWidth = usable.length > 1 ? Math.max(3, chartW / usable.length - 4) : 12;

  return (
    <View onLayout={(event) => setWidth(event.nativeEvent.layout.width)} style={{ height }}>
      {width > 0 ? (
        <Svg width={width} height={height}>
          {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
            const value = max - (max - min) * fraction;
            const y = padding.top + chartH * fraction;
            return (
              <React.Fragment key={String(fraction)}>
                <Line x1={padding.left} y1={y} x2={width - padding.right} y2={y} stroke={colors.line} strokeWidth={1} />
                <SvgText x={padding.left - 5} y={y + 3} fontSize={9} fill={colors.muted} textAnchor="end">
                  {String(Math.round(value))}
                </SvgText>
              </React.Fragment>
            );
          })}
          {usable.map((p, index) => {
            if (p.min === null || p.min === undefined || p.max === null || p.max === undefined) return null;
            const yTop = yFor(p.max);
            const yBottom = yFor(p.min);
            return (
              <Rect
                key={'band-' + index}
                x={xFor(index) - barWidth / 2}
                y={yTop}
                width={barWidth}
                height={Math.max(2, yBottom - yTop)}
                fill={color}
                opacity={0.14}
                rx={3}
              />
            );
          })}
          <Path d={meanPath} stroke={color} strokeWidth={2.5} fill="none" strokeLinecap="round" strokeLinejoin="round" />
          {usable.map((p, index) => (
            <Circle key={'dot-' + index} cx={xFor(index)} cy={yFor(p.mean as number)} r={3} fill={color} />
          ))}
          {usable.length > 0 ? (
            <SvgText x={padding.left} y={height - 6} fontSize={9} fill={colors.muted}>
              {shortLabel(usable[0].label)}
            </SvgText>
          ) : null}
          {usable.length > 1 ? (
            <SvgText x={width - padding.right} y={height - 6} fontSize={9} fill={colors.muted} textAnchor="end">
              {shortLabel(usable[usable.length - 1].label)}
            </SvgText>
          ) : null}
        </Svg>
      ) : null}
      <View style={{ position: 'absolute', top: 0, right: 0 }}>
        <AppText variant="tiny" color={colors.muted}>
          {unit}
        </AppText>
      </View>
    </View>
  );
}

function shortLabel(label: string): string {
  if (!label) return '';
  const parts = label.split(' ');
  if (parts.length > 1) return parts[1] || parts[0];
  return label;
}

export function Sparkline({ values, color = colors.primary }: { values: number[]; color?: string }) {
  const [width, setWidth] = useState(0);
  if (values.length < 2) return null;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;
  const path = values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * width;
      const y = 28 - ((v - min) / range) * 24;
      return (i === 0 ? 'M' : 'L') + x + ' ' + y;
    })
    .join(' ');
  return (
    <View onLayout={(e) => setWidth(e.nativeEvent.layout.width)} style={{ height: 30, marginTop: spacing.xs }}>
      {width > 0 ? (
        <Svg width={width} height={30}>
          <Path d={path} stroke={color} strokeWidth={2} fill="none" />
        </Svg>
      ) : null}
    </View>
  );
}
