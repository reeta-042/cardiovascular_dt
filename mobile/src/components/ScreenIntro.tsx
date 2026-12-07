import React from 'react';
import { View } from 'react-native';
import { colors, spacing } from '../theme';
import { AppText } from './ui';

/** Editorial page opener: kicker, serif title, one calm sentence. */
export function ScreenIntro({
  kicker,
  title,
  subtitle,
  action,
}: {
  kicker: string;
  title: string;
  subtitle?: string;
  action?: React.ReactNode;
}) {
  return (
    <View style={{ marginTop: spacing.md, marginBottom: spacing.lg }}>
      <View style={{ flexDirection: 'row', alignItems: 'flex-start', justifyContent: 'space-between' }}>
        <View style={{ flex: 1, paddingRight: spacing.md }}>
          <AppText variant="kicker" color={colors.primary} style={{ marginBottom: 8 }}>
            {kicker}
          </AppText>
          <AppText variant="display">{title}</AppText>
          {subtitle ? (
            <AppText variant="body" color={colors.muted} style={{ marginTop: 8, lineHeight: 22 }}>
              {subtitle}
            </AppText>
          ) : null}
        </View>
        {action}
      </View>
    </View>
  );
}
