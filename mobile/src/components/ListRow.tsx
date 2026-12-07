import React from 'react';
import { Pressable, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { colors, radius, spacing } from '../theme';
import { AppText } from './ui';

export function ListRow({
  icon,
  title,
  caption,
  value,
  onPress,
  last,
  tone = 'default',
}: {
  icon?: keyof typeof Ionicons.glyphMap;
  title: string;
  caption?: string;
  value?: string;
  onPress?: () => void;
  last?: boolean;
  tone?: 'default' | 'danger';
}) {
  return (
    <Pressable
      onPress={onPress}
      disabled={!onPress}
      style={({ pressed }) => ({
        flexDirection: 'row',
        alignItems: 'center',
        paddingVertical: 14,
        borderBottomWidth: last ? 0 : 1,
        borderBottomColor: colors.line,
        opacity: pressed ? 0.65 : 1,
      })}
    >
      {icon ? (
        <View
          style={{
            width: 38,
            height: 38,
            borderRadius: 19,
            backgroundColor: tone === 'danger' ? colors.dangerSoft : colors.surfaceSunken,
            alignItems: 'center',
            justifyContent: 'center',
            marginRight: spacing.md,
          }}
        >
          <Ionicons name={icon} size={17} color={tone === 'danger' ? colors.danger : colors.inkSoft} />
        </View>
      ) : null}
      <View style={{ flex: 1 }}>
        <AppText variant="bodyStrong" color={tone === 'danger' ? colors.danger : colors.ink}>
          {title}
        </AppText>
        {caption ? (
          <AppText variant="small" color={colors.muted} style={{ marginTop: 2 }} numberOfLines={2}>
            {caption}
          </AppText>
        ) : null}
      </View>
      {value ? (
        <AppText variant="small" color={colors.muted} style={{ marginLeft: spacing.sm }}>
          {value}
        </AppText>
      ) : null}
      {onPress ? (
        <Ionicons name="chevron-forward" size={16} color={colors.mutedLight} style={{ marginLeft: 8 }} />
      ) : null}
    </Pressable>
  );
}

export function ListGroup({ children }: { children: React.ReactNode }) {
  return (
    <View
      style={{
        backgroundColor: colors.surface,
        borderRadius: radius.xl,
        borderWidth: 1,
        borderColor: colors.line,
        paddingHorizontal: spacing.lg,
        marginBottom: spacing.md,
      }}
    >
      {children}
    </View>
  );
}
