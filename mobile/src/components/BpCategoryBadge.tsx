import React from 'react';
import { View } from 'react-native';
import { bpVisual, darkBpFg } from '../lib/bp';
import { colors, radius } from '../theme';
import { AppText } from './ui';

export function BpCategoryBadge({
  category,
  large,
  onDark,
}: {
  category?: string | null;
  large?: boolean;
  onDark?: boolean;
}) {
  const visual = bpVisual(category);
  const fg = onDark ? darkBpFg[visual.label] || colors.creamSoft : visual.fg;
  return (
    <View
      style={{
        backgroundColor: onDark ? 'transparent' : visual.bg,
        borderColor: onDark ? 'rgba(244,239,230,0.22)' : visual.border,
        borderWidth: 1,
        borderRadius: radius.pill,
        paddingHorizontal: large ? 14 : 10,
        paddingVertical: large ? 7 : 4,
        alignSelf: 'flex-start',
        flexDirection: 'row',
        alignItems: 'center',
      }}
    >
      <View
        style={{
          width: 5,
          height: 5,
          borderRadius: 3,
          backgroundColor: fg,
          marginRight: 6,
        }}
      />
      <AppText
        variant={large ? 'bodyStrong' : 'tiny'}
        color={fg}
        style={!large ? { textTransform: 'uppercase' } : { fontSize: 13 }}
      >
        {visual.label}
      </AppText>
    </View>
  );
}
