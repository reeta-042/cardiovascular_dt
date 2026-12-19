import React from 'react';
import { View } from 'react-native';
import { colors, fonts, radius } from '../theme';
import { AppText } from './ui';

export function MetricTile({
  label,
  value,
  unit,
  hint,
  tone = 'default',
  validated,
}: {
  label: string;
  value: string;
  unit?: string;
  hint?: string;
  tone?: 'default' | 'danger' | 'warn' | 'success' | 'primary' | 'accent';
  validated?: boolean;
}) {
  const tones: Record<string, string> = {
    default: colors.ink,
    danger: colors.danger,
    warn: colors.warn,
    success: colors.success,
    primary: colors.primaryDark,
    accent: colors.accent,
  };
  return (
    <View
      style={{
        flex: 1,
        flexBasis: 96,
        minWidth: 96,
        backgroundColor: colors.surface,
        borderWidth: 1,
        borderColor: colors.line,
        borderRadius: radius.lg,
        padding: 14,
      }}
    >
      <AppText variant="kicker" color={colors.muted} numberOfLines={1}>
        {label}
      </AppText>
      <View style={{ flexDirection: 'row', alignItems: 'baseline', marginTop: 8 }}>
        <AppText
          style={{
            fontFamily: fonts.bold,
            fontSize: 26,
            lineHeight: 28,
            letterSpacing: -0.9,
            color: tones[tone],
            fontVariant: ['tabular-nums'],
          }}
        >
          {value}
        </AppText>
        {unit ? (
          <AppText variant="micro" color={colors.muted} style={{ marginLeft: 4 }}>
            {unit}
          </AppText>
        ) : null}
      </View>
      {hint ? (
        <AppText
          variant="micro"
          color={validated === false ? colors.warn : colors.muted}
          style={{ marginTop: 7 }}
        >
          {hint}
        </AppText>
      ) : null}
    </View>
  );
}
