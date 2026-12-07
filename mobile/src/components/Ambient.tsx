import React from 'react';
import { StyleSheet } from 'react-native';
import Svg, { Defs, RadialGradient, Rect, Stop } from 'react-native-svg';
import { colors } from '../theme';

/**
 * Static porcelain ground with two very soft glows. One SVG, no animation,
 * so it costs nothing while still keeping the app from looking like flat grey.
 */
export function Ambient() {
  return (
    <Svg style={StyleSheet.absoluteFill} pointerEvents="none">
      <Defs>
        <RadialGradient id="ctWarm" cx="88%" cy="-6%" r="90%">
          <Stop offset="0" stopColor="#E8C4B4" stopOpacity="0.5" />
          <Stop offset="0.55" stopColor="#E8C4B4" stopOpacity="0.13" />
          <Stop offset="1" stopColor={colors.bg} stopOpacity="0" />
        </RadialGradient>
        <RadialGradient id="ctCool" cx="-8%" cy="104%" r="85%">
          <Stop offset="0" stopColor="#BFD8D2" stopOpacity="0.5" />
          <Stop offset="0.6" stopColor="#BFD8D2" stopOpacity="0.12" />
          <Stop offset="1" stopColor={colors.bg} stopOpacity="0" />
        </RadialGradient>
        <RadialGradient id="ctCore" cx="50%" cy="40%" r="72%">
          <Stop offset="0" stopColor="#FBF8F1" stopOpacity="0.9" />
          <Stop offset="1" stopColor={colors.bg} stopOpacity="0" />
        </RadialGradient>
      </Defs>
      <Rect width="100%" height="100%" fill={colors.bg} />
      <Rect width="100%" height="100%" fill="url(#ctCore)" />
      <Rect width="100%" height="100%" fill="url(#ctWarm)" />
      <Rect width="100%" height="100%" fill="url(#ctCool)" />
    </Svg>
  );
}
