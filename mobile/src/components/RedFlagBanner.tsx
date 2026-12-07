import React from 'react';
import { View } from 'react-native';
import { colors, spacing } from '../theme';
import { AppText } from './ui';

export function RedFlagBanner({ flags }: { flags?: string[] }) {
  if (!flags || flags.length === 0) return null;
  return (
    <View
      style={{
        backgroundColor: colors.panel,
        borderRadius: 24,
        borderWidth: 1,
        borderColor: 'rgba(211,40,60,0.55)',
        padding: spacing.xl,
        marginBottom: spacing.md,
        overflow: 'hidden',
      }}
    >
      <View
        style={{
          position: 'absolute',
          left: -30,
          top: -50,
          width: 160,
          height: 160,
          borderRadius: 80,
          backgroundColor: 'rgba(211,40,60,0.22)',
        }}
      />
      <View style={{ flexDirection: 'row', alignItems: 'center', marginBottom: spacing.sm }}>
        <View
          style={{
            width: 26,
            height: 26,
            borderRadius: 13,
            borderWidth: 1,
            borderColor: colors.primary,
            alignItems: 'center',
            justifyContent: 'center',
            marginRight: spacing.sm,
          }}
        >
          <AppText variant="small" color={colors.primary} style={{ fontWeight: '800' }}>
            !
          </AppText>
        </View>
        <AppText variant="kicker" color={colors.primary}>
          Clinical flag
        </AppText>
      </View>
      <AppText variant="h2" color={colors.cream} style={{ marginBottom: 6 }}>
        Needs attention
      </AppText>
      {flags.map((flag) => (
        <AppText key={flag} variant="small" color="rgba(244,239,230,0.72)" style={{ marginTop: 3, lineHeight: 19 }}>
          {'\u2022  ' + flag}
        </AppText>
      ))}
    </View>
  );
}
