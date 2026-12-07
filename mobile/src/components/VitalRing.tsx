import React, { useEffect, useState } from 'react';
import { Animated, View } from 'react-native';
import Svg, { Circle } from 'react-native-svg';
import { colors, fonts } from '../theme';
import { AppText } from './ui';

const AnimatedCircle = Animated.createAnimatedComponent(Circle);

export function VitalRing({
  value,
  min,
  max,
  size = 132,
  strokeWidth = 6,
  color = colors.primary,
  trackColor = 'rgba(244,239,230,0.16)',
  unit,
  label,
  valueColor = colors.cream,
  subtitle,
}: {
  value: number | null;
  min: number;
  max: number;
  size?: number;
  strokeWidth?: number;
  color?: string;
  trackColor?: string;
  unit?: string;
  label?: string;
  valueColor?: string;
  subtitle?: string;
}) {
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  const clamped = value === null ? 0 : Math.max(0, Math.min(1, (value - min) / (max - min)));
  const [progress] = useState(() => new Animated.Value(0));

  useEffect(() => {
    Animated.timing(progress, {
      toValue: clamped,
      duration: 900,
      useNativeDriver: false,
    }).start();
  }, [clamped, progress]);

  const offset = progress.interpolate({
    inputRange: [0, 1],
    outputRange: [circumference, 0],
  });

  return (
    <View style={{ width: size, height: size, alignItems: 'center', justifyContent: 'center' }}>
      <Svg width={size} height={size} style={{ position: 'absolute', transform: [{ rotate: '-90deg' }] }}>
        <Circle cx={size / 2} cy={size / 2} r={radius} stroke={trackColor} strokeWidth={strokeWidth} fill="none" />
        <AnimatedCircle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          stroke={color}
          strokeWidth={strokeWidth}
          fill="none"
          strokeDasharray={circumference + ' ' + circumference}
          strokeDashoffset={offset as unknown as number}
          strokeLinecap="round"
        />
      </Svg>
      <View style={{ alignItems: 'center', paddingHorizontal: 8 }}>
        <AppText
          style={{
            fontFamily: fonts.bold,
            fontSize: size > 150 ? 44 : 34,
            lineHeight: size > 150 ? 46 : 36,
            letterSpacing: -1.4,
            color: valueColor,
            fontVariant: ['tabular-nums'],
          }}
        >
          {value === null ? '--' : Math.round(value)}
        </AppText>
        {unit ? (
          <AppText variant="tiny" color="rgba(244,239,230,0.55)" style={{ marginTop: 1 }}>
            {unit}
          </AppText>
        ) : null}
        {label ? (
          <AppText variant="kicker" color="rgba(244,239,230,0.5)" style={{ marginTop: 6 }}>
            {label}
          </AppText>
        ) : null}
        {subtitle ? (
          <AppText variant="micro" color="rgba(244,239,230,0.4)" style={{ marginTop: 2 }}>
            {subtitle}
          </AppText>
        ) : null}
      </View>
    </View>
  );
}
