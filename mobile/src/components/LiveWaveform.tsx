import React, { useState } from 'react';
import { View } from 'react-native';
import Svg, { Defs, Line, LinearGradient, Path, Stop } from 'react-native-svg';
import { colors } from '../theme';
import { AppText } from './ui';

function tracePath(values: number[], width: number, top: number, height: number): string {
  const finite = values.filter(Number.isFinite);
  if (finite.length < 2 || width <= 0) return '';
  const limit = 240;
  const stride = Math.max(1, Math.floor(finite.length / limit));
  const sampled: number[] = [];
  for (let i = 0; i < finite.length; i += stride) sampled.push(finite[i]);
  if (sampled.length < 2) sampled.push(finite[finite.length - 1]);
  let min = Infinity;
  let max = -Infinity;
  for (const value of sampled) {
    if (value < min) min = value;
    if (value > max) max = value;
  }
  const range = max - min || 1;
  const mid = top + height / 2;
  const scale = (height * 0.42) / range;
  let path = '';
  for (let i = 0; i < sampled.length; i += 1) {
    const x = (i / (sampled.length - 1)) * width;
    const y = mid - (sampled[i] - (min + max) / 2) * scale;
    path += (i === 0 ? 'M' : 'L') + x.toFixed(1) + ' ' + y.toFixed(1) + ' ';
  }
  return path.trim();
}

export function LiveWaveform({
  ecg,
  ppg,
  height = 190,
  active = true,
}: {
  ecg: number[];
  ppg: number[];
  height?: number;
  active?: boolean;
}) {
  const [width, setWidth] = useState(0);
  const topHeight = height * 0.56;
  const bottomTop = height * 0.64;
  const bottomHeight = height * 0.36;
  const ecgPath = tracePath(ecg, width, 4, topHeight);
  const ppgPath = tracePath(ppg, width, bottomTop, bottomHeight);

  return (
    <View
      onLayout={(event) => setWidth(event.nativeEvent.layout.width)}
      style={{ height, width: '100%', backgroundColor: colors.panel, borderRadius: 20, overflow: 'hidden' }}
    >
      {width > 0 ? (
        <Svg width={width} height={height}>
          <Defs>
            <LinearGradient id="ctEcg" x1="0" y1="0" x2="1" y2="0">
              <Stop offset="0" stopColor={colors.primary} stopOpacity="0.05" />
              <Stop offset="0.2" stopColor={colors.primary} stopOpacity="1" />
              <Stop offset="0.8" stopColor={colors.primary} stopOpacity="1" />
              <Stop offset="1" stopColor={colors.primary} stopOpacity="0.08" />
            </LinearGradient>
            <LinearGradient id="ctPpg" x1="0" y1="0" x2="1" y2="0">
              <Stop offset="0" stopColor="#6FD8C5" stopOpacity="0.05" />
              <Stop offset="0.25" stopColor="#6FD8C5" stopOpacity="1" />
              <Stop offset="0.8" stopColor="#6FD8C5" stopOpacity="1" />
              <Stop offset="1" stopColor="#6FD8C5" stopOpacity="0.08" />
            </LinearGradient>
          </Defs>
          <Line x1="0" y1={topHeight / 2 + 4} x2={width} y2={topHeight / 2 + 4} stroke="rgba(244,239,230,0.08)" strokeWidth={1} />
          <Line x1="0" y1={bottomTop + bottomHeight / 2} x2={width} y2={bottomTop + bottomHeight / 2} stroke="rgba(244,239,230,0.08)" strokeWidth={1} />
          {active && ecgPath ? <Path d={ecgPath} stroke="url(#ctEcg)" strokeWidth={1.5} fill="none" strokeLinecap="round" strokeLinejoin="round" /> : null}
          {active && ppgPath ? <Path d={ppgPath} stroke="url(#ctPpg)" strokeWidth={1.5} fill="none" strokeLinecap="round" strokeLinejoin="round" /> : null}
        </Svg>
      ) : null}
      <View pointerEvents="none" style={{ position: 'absolute', top: 8, left: 12, flexDirection: 'row', alignItems: 'center' }}>
        <View style={{ width: 6, height: 6, borderRadius: 3, backgroundColor: colors.primary, marginRight: 5 }} />
        <AppText variant="micro" color="rgba(244,239,230,0.72)">
          ECG (red)
        </AppText>
      </View>
      <View pointerEvents="none" style={{ position: 'absolute', top: bottomTop, left: 12, flexDirection: 'row', alignItems: 'center' }}>
        <View style={{ width: 6, height: 6, borderRadius: 3, backgroundColor: '#6FD8C5', marginRight: 5 }} />
        <AppText variant="micro" color="rgba(244,239,230,0.72)">
          PPG (cyan)
        </AppText>
      </View>
    </View>
  );
}
