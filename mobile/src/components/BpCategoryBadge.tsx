import React from 'react';
import { View } from 'react-native';
import { bpVisual } from '../lib/bp';
import { colors, radius } from '../theme';
import { AppText } from './ui';

export function BpCategoryBadge({ category, large }: { category?: string | null; large?: boolean }) {
  const visual = bpVisual(category);
  return (
    <View
      style={{
        backgroundColor: visual.bg,
        borderColor: visual.border,
        borderWidth: 1,
        borderRadius: radius.pill,
        paddingHorizontal: large ? 14 : 10,
        paddingVertical: large ? 6 : 3,
        alignSelf: 'flex-start',
      }}
    >
      <AppText
        variant={large ? 'bodyStrong' : 'tiny'}
        color={visual.fg}
        style={!large ? { textTransform: 'uppercase' } : undefined}
      >
        {visual.label}
      </AppText>
    </View>
  );
}
