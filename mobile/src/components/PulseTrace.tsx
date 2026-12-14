import React, { useState } from 'react';
import { View } from 'react-native';
import Svg, { Defs, LinearGradient, Path, Stop } from 'react-native-svg';
import { colors } from '../theme';

function pulsePath(width: number, height: number): string {
  const mid = height * 0.58;
  const amp = height * 0.34;
  const points: string[] = [];
  const n = 320;
  for (let i = 0; i <= n; i += 1) {
    const t = (i / n) * 1.8;
    const x = (i / n) * width;
    let v = 0;
    const c = t % 1;
    const bump = (center: number, spread: number, a: number) =>
      a * Math.exp(-Math.pow((c - center) / spread, 2) * 0.5);
    v += bump(0.12, 0.045, 0.10);
    v -= bump(0.19, 0.012, 0.22);
    v += bump(0.215, 0.010, 1);
    v -= bump(0.245, 0.014, 0.34);
    v += bump(0.36, 0.06, 0.22);
    const y = mid - v * amp;
    points.push((i === 0 ? 'M' : 'L') + x.toFixed(1) + ' ' + y.toFixed(1));
  }
  return points.join(' ');
}

export function PulseTrace({
  height = 54,
  color = colors.primary,
  dim = colors.panelLine,
}: {
  height?: number;
  color?: string;
  dim?: string;
}) {
  const [width, setWidth] = useState(0);
  return (
    <View onLayout={(e) => setWidth(e.nativeEvent.layout.width)} style={{ height, width: '100%' }}>
      {width > 0 ? (
        <Svg width={width} height={height}>
          <Defs>
            <LinearGradient id="ctPulse" x1="0" y1="0" x2="1" y2="0">
              <Stop offset="0" stopColor={color} stopOpacity="0.05" />
              <Stop offset="0.35" stopColor={color} stopOpacity="0.95" />
              <Stop offset="0.7" stopColor={color} stopOpacity="0.95" />
              <Stop offset="1" stopColor={color} stopOpacity="0.1" />
            </LinearGradient>
          </Defs>
          <Path d={pulsePath(width, height)} stroke={dim} strokeWidth={6} fill="none" strokeLinecap="round" />
          <Path d={pulsePath(width, height)} stroke="url(#ctPulse)" strokeWidth={1.6} fill="none" strokeLinecap="round" />
        </Svg>
      ) : null}
    </View>
  );
}
