import React, { useState } from 'react';
import { View } from 'react-native';
import Svg, { Defs, Line, LinearGradient, Path, Stop } from 'react-native-svg';
import { colors } from '../theme';
import { AppText } from './ui';

export function WaveformChart({
  x,
  y,
  height = 160,
  color = colors.primary,
  fill,
  showBaseline = true,
}: {
  x?: number[];
  y?: number[];
  height?: number;
  color?: string;
  fill?: string;
  showBaseline?: boolean;
}) {
  const [width, setWidth] = useState(0);
  if (!x || !y || x.length < 2 || y.length < 2) {
    return (
      <View style={{ height, alignItems: 'center', justifyContent: 'center' }}>
        <AppText variant="small" color={colors.muted}>
          No waveform available.
        </AppText>
      </View>
    );
  }
  const minY = Math.min(...y);
  const maxY = Math.max(...y);
  const rangeY = maxY - minY || 1;
  const minX = Math.min(...x);
  const maxX = Math.max(...x);
  const rangeX = maxX - minX || 1;
  const pad = 10;
  const points = y
    .map((value, index) => {
      const px = pad + ((x[index] - minX) / rangeX) * Math.max(1, width - pad * 2);
      const py = pad + (1 - (value - minY) / rangeY) * (height - pad * 2);
      return (index === 0 ? 'M' : 'L') + px.toFixed(1) + ' ' + py.toFixed(1);
    })
    .join(' ');
  const area = points + ' L ' + (width - pad) + ' ' + (height - pad) + ' L ' + pad + ' ' + (height - pad) + ' Z';

  return (
    <View onLayout={(e) => setWidth(e.nativeEvent.layout.width)} style={{ height }}>
      {width > 0 ? (
        <Svg width={width} height={height}>
          <Defs>
            <LinearGradient id="ctWave" x1="0" y1="0" x2="0" y2="1">
              <Stop offset="0" stopColor={fill || color} stopOpacity="0.24" />
              <Stop offset="1" stopColor={fill || color} stopOpacity="0" />
            </LinearGradient>
          </Defs>
          {showBaseline ? (
            <Line x1={0} y1={height - pad} x2={width} y2={height - pad} stroke={colors.line} strokeWidth={1} />
          ) : null}
          <Path d={area} fill="url(#ctWave)" />
          <Path d={points} stroke={color} strokeWidth={5} opacity={0.12} fill="none" strokeLinejoin="round" />
          <Path d={points} stroke={color} strokeWidth={1.8} fill="none" strokeLinejoin="round" strokeLinecap="round" />
        </Svg>
      ) : null}
    </View>
  );
}
