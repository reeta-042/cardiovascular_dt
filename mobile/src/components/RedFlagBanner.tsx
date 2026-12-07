import React from 'react';
import { View } from 'react-native';
import { colors, spacing } from '../theme';
import { AppText, Card } from './ui';

export function RedFlagBanner({ flags }: { flags?: string[] }) {
  if (!flags || flags.length === 0) return null;
  return (
    <Card tone="danger" style={{ borderLeftWidth: 5, borderLeftColor: colors.danger }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', marginBottom: spacing.xs }}>
        <View
          style={{
            width: 22,
            height: 22,
            borderRadius: 11,
            backgroundColor: colors.danger,
            alignItems: 'center',
            justifyContent: 'center',
            marginRight: spacing.sm,
          }}
        >
          <AppText variant="small" color={colors.white} style={{ fontWeight: '800' }}>
            !
          </AppText>
        </View>
        <AppText variant="h3" color={colors.danger}>
          Needs attention
        </AppText>
      </View>
      {flags.map((flag) => (
        <AppText key={flag} variant="small" color={colors.inkSoft} style={{ marginTop: 3, lineHeight: 19 }}>
          {'\u2022  ' + flag}
        </AppText>
      ))}
    </Card>
  );
}
