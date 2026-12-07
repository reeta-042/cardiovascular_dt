import React, { useState } from 'react';
import { View } from 'react-native';
import Svg, { Line, Path } from 'react-native-svg';
import { colors } from '../theme';
import { AppText } from './ui';

export function WaveformChart({
  x,
  y,
  height = 160,
  color = colors.primary,
  fill,
}: {
  x?: number[];
  y?: number[];
  height?: number;
  color?: string;
  fill?: string;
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
  const pad = 8;
  const points = y
    .map((value, index) => {
      const px = pad + ((x[index] - minX) / rangeX) * Math.max(1, width - pad * 2);
      const py = pad + (1 - (value - minY) / rangeY) * (height - pad * 2);
      return (index === 0 ? 'M' : 'L') + px.toFixed(1) + ' ' + py.toFixed(1);
    })
    .join(' ');

  return (
    <View onLayout={(e) => setWidth(e.nativeEvent.layout.width)} style={{ height }}>
      {width > 0 ? (
        <Svg width={width} height={height}>
          <Line x1={0} y1={height - pad} x2={width} y2={height - pad} stroke={colors.line} />
          {fill ? (
            <Path d={points + ' L ' + (width - pad) + ' ' + (height - pad) + ' L ' + pad + ' ' + (height - pad) + ' Z'} fill={fill} opacity={0.25} />
          ) : null}
          <Path d={points} stroke={color} strokeWidth={2} fill="none" strokeLinejoin="round" />
        </Svg>
      ) : null}
    </View>
  );
}
