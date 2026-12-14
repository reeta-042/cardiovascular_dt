import React, { useId, useState } from 'react';
import { View } from 'react-native';
import Svg, { Defs, Line, LinearGradient, Path, Stop } from 'react-native-svg';
import { colors } from '../theme';
import { AppText } from './ui';

type WaveformChartProps = {
  x?: number[];
  y?: number[];
  height?: number;
  color?: string;
  fill?: string;
  showBaseline?: boolean;
};

export function WaveformChart({
  x,
  y,
  height = 160,
  color = colors.primary,
  fill,
  showBaseline = true,
}: WaveformChartProps) {
  const [width, setWidth] = useState(0);
  const gradientId = 'wave-fill-' + useId().replace(/[^a-zA-Z0-9_-]/g, '');

  if (!y || y.length < 2) return <EmptyWaveform height={height} />;

  const hasUsableX = !!x && x.length === y.length && x.every(Number.isFinite);
  const samples = y.flatMap((value, index) => {
    if (!Number.isFinite(value)) return [];
    return [{ x: hasUsableX ? x![index] : index, y: value }];
  });

  if (samples.length < 2) return <EmptyWaveform height={height} />;

  const minY = Math.min(...samples.map((sample) => sample.y));
  const maxY = Math.max(...samples.map((sample) => sample.y));
  const rangeY = maxY - minY;
  const minX = Math.min(...samples.map((sample) => sample.x));
  const maxX = Math.max(...samples.map((sample) => sample.x));
  const rangeX = maxX - minX || 1;
  const pad = 10;
  const chartHeight = Math.max(1, height - pad * 2);
  const chartWidth = Math.max(1, width - pad * 2);
  const path = samples
    .map((sample, index) => {
      const px = pad + ((sample.x - minX) / rangeX) * chartWidth;
      const py = rangeY === 0
        ? height / 2
        : pad + (1 - (sample.y - minY) / rangeY) * chartHeight;
      return (index === 0 ? 'M' : 'L') + px.toFixed(1) + ' ' + py.toFixed(1);
    })
    .join(' ');
  const area = path + ' L ' + (width - pad) + ' ' + (height - pad) + ' L ' + pad + ' ' + (height - pad) + ' Z';
  const description = `${samples.length} waveform samples, values from ${minY.toFixed(1)} to ${maxY.toFixed(1)}.`;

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
              <Stop offset="0" stopColor={fill || color} stopOpacity="0.24" />
              <Stop offset="1" stopColor={fill || color} stopOpacity="0" />
            </LinearGradient>
          </Defs>
          {showBaseline ? (
            <Line x1={0} y1={height - pad} x2={width} y2={height - pad} stroke={colors.line} strokeWidth={1} />
          ) : null}
          <Path d={area} fill={'url(#' + gradientId + ')'} />
          <Path d={path} stroke={color} strokeWidth={5} opacity={0.12} fill="none" strokeLinejoin="round" />
          <Path d={path} stroke={color} strokeWidth={1.8} fill="none" strokeLinejoin="round" strokeLinecap="round" />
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
