import React from 'react';
import { colors, spacing } from '../theme';
import { AppText, Card } from './ui';

export function HypotheticalBanner({ text }: { text?: string }) {
  return (
    <Card tone="flat" style={{ borderLeftWidth: 4, borderLeftColor: colors.violet, paddingVertical: spacing.md }}>
      <AppText variant="small" color={colors.violet} style={{ fontWeight: '700' }}>
        Hypothetical scenario
      </AppText>
      <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 2, lineHeight: 18 }}>
        {text || 'Not a clinical measurement or treatment recommendation.'}
      </AppText>
    </Card>
  );
}
