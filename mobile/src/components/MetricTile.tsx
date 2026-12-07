import React from 'react';
import { View } from 'react-native';
import { colors, radius, spacing } from '../theme';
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
  tone?: 'default' | 'danger' | 'warn' | 'success' | 'primary' | 'violet';
  validated?: boolean;
}) {
  const tones: Record<string, string> = {
    default: colors.ink,
    danger: colors.danger,
    warn: colors.warn,
    success: colors.success,
    primary: colors.primary,
    violet: colors.violet,
  };
  return (
    <View
      style={{
        flex: 1,
        flexBasis: 100,
        minWidth: 100,
        backgroundColor: colors.surface,
        borderWidth: 1,
        borderColor: colors.line,
        borderRadius: radius.md,
        padding: spacing.md,
      }}
    >
      <AppText variant="tiny" color={colors.muted} style={{ textTransform: 'uppercase' }}>
        {label}
      </AppText>
      <View style={{ flexDirection: 'row', alignItems: 'flex-end', marginTop: 4 }}>
        <AppText variant="title" color={tones[tone]} style={{ fontSize: 27 }}>
          {value}
        </AppText>
        {unit ? (
          <AppText variant="small" color={colors.muted} style={{ marginLeft: 3, marginBottom: 4 }}>
            {unit}
          </AppText>
        ) : null}
      </View>
      {hint ? (
        <AppText variant="tiny" color={validated === false ? colors.warn : colors.muted} style={{ marginTop: 4 }}>
          {hint}
        </AppText>
      ) : null}
    </View>
  );
}
