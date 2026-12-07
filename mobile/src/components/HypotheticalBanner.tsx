import React from 'react';
import { View } from 'react-native';
import { colors, radius, spacing } from '../theme';
import { AppText } from './ui';

export function HypotheticalBanner({ text }: { text?: string }) {
  return (
    <View
      style={{
        backgroundColor: colors.surfaceAlt,
        borderRadius: radius.lg,
        borderWidth: 1,
        borderColor: colors.lineStrong,
        borderStyle: 'dashed',
        paddingHorizontal: spacing.lg,
        paddingVertical: spacing.md,
        marginBottom: spacing.md,
      }}
    >
      <AppText variant="kicker" color={colors.accent}>
        Simulation · not a measurement
      </AppText>
      <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 4, lineHeight: 18 }}>
        {text || 'Not a clinical measurement or treatment recommendation.'}
      </AppText>
    </View>
  );
}
