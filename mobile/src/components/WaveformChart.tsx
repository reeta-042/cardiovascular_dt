import React, { useId, useState } from 'react';
import { View } from 'react-native';
import Svg, { Defs, Line, LinearGradient, Path, Stop } from 'react-native-svg';
import { colors } from '../theme';
import { AppText } from './ui';

export interface WaveformSeries {
  name?: string;
  x?: number[];
  y: number[];
  color: string;
}

type WaveformChartProps = {
  x?: number[];
  y?: number[];
  series?: WaveformSeries[];
  height?: number;
  color?: string;
  fill?: string;
  showBaseline?: boolean;
};

export function WaveformChart({
  x,
  y,
  series,
  height = 160,
  color = colors.primary,
  fill,
  showBaseline = true,
}: WaveformChartProps) {
  const [width, setWidth] = useState(0);
  const gradientId = 'wave-fill-' + useId().replace(/[^a-zA-Z0-9_-]/g, '');

  const rawSeries: WaveformSeries[] =
    series && series.length > 0
      ? series
      : y && y.length >= 2
        ? [{ x, y, color }]
        : [];

  const parsedSeries = rawSeries
    .map((item) => {
      const hasUsableX = !!item.x && item.x.length === item.y.length && item.x.every(Number.isFinite);
      const points = item.y.flatMap((value, index) => {
        if (!Number.isFinite(value)) return [];
        return [{ x: hasUsableX ? item.x![index] : index, y: value }];
      });
      return { ...item, points };
    })
    .filter((item) => item.points.length >= 2);

  if (parsedSeries.length === 0) return <EmptyWaveform height={height} />;

  const allPoints = parsedSeries.flatMap((item) => item.points);
  const minY = Math.min(...allPoints.map((sample) => sample.y));
  const maxY = Math.max(...allPoints.map((sample) => sample.y));
  const rangeY = maxY - minY;
  const minX = Math.min(...allPoints.map((sample) => sample.x));
  const maxX = Math.max(...allPoints.map((sample) => sample.x));
  const rangeX = maxX - minX || 1;
  const pad = 10;
  const chartHeight = Math.max(1, height - pad * 2);
  const chartWidth = Math.max(1, width - pad * 2);

  const buildPath = (points: { x: number; y: number }[]) =>
    points
      .map((sample, index) => {
        const px = pad + ((sample.x - minX) / rangeX) * chartWidth;
        const py = rangeY === 0 ? height / 2 : pad + (1 - (sample.y - minY) / rangeY) * chartHeight;
        return (index === 0 ? 'M' : 'L') + px.toFixed(1) + ' ' + py.toFixed(1);
      })
      .join(' ');

  const primaryPath = buildPath(parsedSeries[0].points);
  const area =
    primaryPath +
    ' L ' +
    Math.max(pad, width - pad) +
    ' ' +
    (height - pad) +
    ' L ' +
    pad +
    ' ' +
    (height - pad) +
    ' Z';
  const description = `${parsedSeries.length} waveform series, values from ${minY.toFixed(1)} to ${maxY.toFixed(1)}.`;

  return (
    <View
      accessible
      accessibilityRole="image"
      accessibilityLabel={description}
      onLayout={(event) => setWidth(event.nativeEvent.layout.width)}
      style={{ height, width: '100%' }}
    >
      {width > 0 ? (
        <Svg width={width} height={height}>
          <Defs>
            <LinearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
              <Stop offset="0" stopColor={fill || parsedSeries[0].color} stopOpacity="0.18" />
              <Stop offset="1" stopColor={fill || parsedSeries[0].color} stopOpacity="0" />
            </LinearGradient>
          </Defs>
          {showBaseline ? (
            <Line x1={0} y1={height - pad} x2={width} y2={height - pad} stroke={colors.line} strokeWidth={1} />
          ) : null}
          {parsedSeries.length === 1 ? <Path d={area} fill={'url(#' + gradientId + ')'} /> : null}
          {parsedSeries.map((item, idx) => {
            const d = idx === 0 ? primaryPath : buildPath(item.points);
            return (
              <React.Fragment key={item.name || String(idx)}>
                <Path d={d} stroke={item.color} strokeWidth={4} opacity={0.12} fill="none" strokeLinejoin="round" />
                <Path d={d} stroke={item.color} strokeWidth={2} fill="none" strokeLinejoin="round" strokeLinecap="round" />
              </React.Fragment>
            );
          })}
        </Svg>
      ) : null}
    </View>
  );
}

function EmptyWaveform({ height }: { height: number }) {
  return (
    <View style={{ height, width: '100%', alignItems: 'center', justifyContent: 'center' }}>
      <AppText variant="small" color={colors.muted}>
        No waveform available.
      </AppText>
    </View>
  );
}
