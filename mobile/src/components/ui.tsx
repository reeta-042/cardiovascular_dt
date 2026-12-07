import React from 'react';
import {
  ActivityIndicator,
  Pressable,
  RefreshControl,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
  type TextInputProps,
  type TextStyle,
  type ViewStyle,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { colors, radius, shadow, spacing, typography } from '../theme';

type TextVariant = keyof typeof typography;

export function AppText({
  children,
  variant = 'body',
  color = colors.ink,
  style,
  numberOfLines,
  onPress,
}: {
  children: React.ReactNode;
  variant?: TextVariant;
  color?: string;
  style?: TextStyle;
  numberOfLines?: number;
  onPress?: () => void;
}) {
  return (
    <Text
      style={[typography[variant], { color }, style]}
      numberOfLines={numberOfLines}
      onPress={onPress}
    >
      {children}
    </Text>
  );
}

export function Screen({
  children,
  scroll = true,
  padded = true,
  refreshing,
  onRefresh,
  style,
}: {
  children: React.ReactNode;
  scroll?: boolean;
  padded?: boolean;
  refreshing?: boolean;
  onRefresh?: () => void;
  style?: ViewStyle;
}) {
  const content = (
    <View style={[padded && { padding: spacing.lg }, style]}>{children}</View>
  );
  return (
    <SafeAreaView style={{ flex: 1, backgroundColor: colors.bg }}>
      {scroll ? (
        <ScrollView
          contentContainerStyle={{ paddingBottom: spacing.xxxl }}
          keyboardShouldPersistTaps="handled"
          refreshControl={
            onRefresh ? (
              <RefreshControl refreshing={!!refreshing} onRefresh={onRefresh} tintColor={colors.primary} />
            ) : undefined
          }
        >
          {content}
        </ScrollView>
      ) : (
        content
      )}
    </SafeAreaView>
  );
}

export function Card({
  children,
  style,
  tone = 'default',
}: {
  children: React.ReactNode;
  style?: ViewStyle;
  tone?: 'default' | 'primary' | 'danger' | 'accent' | 'flat';
}) {
  const tones: Record<string, ViewStyle> = {
    default: { backgroundColor: colors.surface },
    primary: { backgroundColor: colors.primarySoft, borderColor: '#BFDCF7' },
    danger: { backgroundColor: colors.dangerSoft, borderColor: '#F3B8B2' },
    accent: { backgroundColor: colors.accentSoft, borderColor: '#B8E4DA' },
    flat: { backgroundColor: colors.surfaceAlt, borderColor: colors.line },
  };
  return (
    <View style={[styles.card, tones[tone], style]}>
      {children}
    </View>
  );
}

export function SectionHeader({
  title,
  action,
  subtitle,
}: {
  title: string;
  subtitle?: string;
  action?: React.ReactNode;
}) {
  return (
    <View style={styles.sectionHeader}>
      <View style={{ flex: 1 }}>
        <AppText variant="h2">{title}</AppText>
        {subtitle ? (
          <AppText variant="small" color={colors.muted} style={{ marginTop: 2 }}>
            {subtitle}
          </AppText>
        ) : null}
      </View>
      {action}
    </View>
  );
}

export function Button({
  label,
  onPress,
  variant = 'primary',
  size = 'md',
  loading,
  disabled,
  icon,
  fullWidth = true,
  style,
}: {
  label: string;
  onPress?: () => void;
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger' | 'success';
  size?: 'sm' | 'md' | 'lg';
  loading?: boolean;
  disabled?: boolean;
  icon?: React.ReactNode;
  fullWidth?: boolean;
  style?: ViewStyle;
}) {
  const palette: Record<string, { bg: string; fg: string; border: string }> = {
    primary: { bg: colors.primary, fg: colors.white, border: colors.primary },
    secondary: { bg: colors.surface, fg: colors.primary, border: colors.primary },
    ghost: { bg: 'transparent', fg: colors.primary, border: 'transparent' },
    danger: { bg: colors.danger, fg: colors.white, border: colors.danger },
    success: { bg: colors.success, fg: colors.white, border: colors.success },
  };
  const p = palette[variant];
  const heights = { sm: 38, md: 48, lg: 54 };
  const isDisabled = disabled || loading;
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityLabel={label}
      onPress={isDisabled ? undefined : onPress}
      style={({ pressed }) => [
        styles.button,
        {
          backgroundColor: p.bg,
          borderColor: p.border,
          height: heights[size],
          opacity: isDisabled ? 0.5 : pressed ? 0.85 : 1,
          alignSelf: fullWidth ? 'stretch' : 'flex-start',
          paddingHorizontal: size === 'sm' ? spacing.md : spacing.lg,
        },
        style,
      ]}
    >
      {loading ? (
        <ActivityIndicator color={p.fg} />
      ) : (
        <>
          {icon}
          <AppText
            variant="bodyStrong"
            color={p.fg}
            style={{ marginLeft: icon ? spacing.sm : 0, fontSize: size === 'sm' ? 13 : 15 }}
          >
            {label}
          </AppText>
        </>
      )}
    </Pressable>
  );
}

export function TextField({
  label,
  error,
  helper,
  containerStyle,
  ...props
}: TextInputProps & {
  label?: string;
  error?: string | null;
  helper?: string;
  containerStyle?: ViewStyle;
}) {
  return (
    <View style={[{ marginBottom: spacing.md }, containerStyle]}>
      {label ? (
        <AppText variant="small" color={colors.inkSoft} style={{ marginBottom: 6 }}>
          {label}
        </AppText>
      ) : null}
      <TextInput
        {...props}
        placeholderTextColor={colors.muted}
        style={[styles.input, props.multiline && { height: 104, textAlignVertical: 'top' }, props.style]}
      />
      {error ? (
        <AppText variant="small" color={colors.danger} style={{ marginTop: 4 }}>
          {error}
        </AppText>
      ) : helper ? (
        <AppText variant="small" color={colors.muted} style={{ marginTop: 4 }}>
          {helper}
        </AppText>
      ) : null}
    </View>
  );
}

export function Chip({
  label,
  selected,
  onPress,
  tone = 'default',
}: {
  label: string;
  selected?: boolean;
  onPress?: () => void;
  tone?: 'default' | 'danger' | 'warn' | 'success' | 'primary';
}) {
  const tones: Record<string, { bg: string; fg: string }> = {
    default: { bg: colors.surfaceAlt, fg: colors.inkSoft },
    danger: { bg: colors.dangerSoft, fg: colors.danger },
    warn: { bg: colors.warnSoft, fg: colors.warn },
    success: { bg: colors.successSoft, fg: colors.success },
    primary: { bg: colors.primarySoft, fg: colors.primary },
  };
  const t = tones[tone];
  return (
    <Pressable
      onPress={onPress}
      accessibilityRole="button"
      style={{
        backgroundColor: selected ? colors.primary : t.bg,
        borderColor: selected ? colors.primary : colors.line,
        borderWidth: 1,
        borderRadius: radius.pill,
        paddingHorizontal: 12,
        paddingVertical: 7,
        marginRight: spacing.sm,
        marginBottom: spacing.sm,
      }}
    >
      <AppText variant="small" color={selected ? colors.white : t.fg}>
        {label}
      </AppText>
    </Pressable>
  );
}

export function Badge({
  label,
  tone = 'default',
  dot,
}: {
  label: string;
  tone?: 'default' | 'danger' | 'warn' | 'success' | 'primary' | 'violet';
  dot?: boolean;
}) {
  const tones: Record<string, { bg: string; fg: string }> = {
    default: { bg: colors.surfaceAlt, fg: colors.muted },
    danger: { bg: colors.dangerSoft, fg: colors.danger },
    warn: { bg: colors.warnSoft, fg: colors.warn },
    success: { bg: colors.successSoft, fg: colors.success },
    primary: { bg: colors.primarySoft, fg: colors.primary },
    violet: { bg: colors.violetSoft, fg: colors.violet },
  };
  const t = tones[tone];
  return (
    <View
      style={{
        flexDirection: 'row',
        alignItems: 'center',
        alignSelf: 'flex-start',
        backgroundColor: t.bg,
        borderRadius: radius.pill,
        paddingHorizontal: 9,
        paddingVertical: 3,
      }}
    >
      {dot ? (
        <View style={{ width: 6, height: 6, borderRadius: 3, backgroundColor: t.fg, marginRight: 5 }} />
      ) : null}
      <AppText variant="tiny" color={t.fg} style={{ textTransform: 'uppercase' }}>
        {label}
      </AppText>
    </View>
  );
}

export function Divider({ style }: { style?: ViewStyle }) {
  return <View style={[{ height: 1, backgroundColor: colors.line }, style]} />;
}

export function EmptyState({
  title,
  message,
  action,
  tone = 'default',
}: {
  title: string;
  message?: string;
  action?: React.ReactNode;
  tone?: 'default' | 'danger';
}) {
  return (
    <View style={styles.empty}>
      <View
        style={{
          width: 52,
          height: 52,
          borderRadius: 26,
          backgroundColor: tone === 'danger' ? colors.dangerSoft : colors.primarySoft,
          alignItems: 'center',
          justifyContent: 'center',
          marginBottom: spacing.md,
        }}
      >
        <AppText variant="title" color={tone === 'danger' ? colors.danger : colors.primary}>
          {tone === 'danger' ? '!' : 'i'}
        </AppText>
      </View>
      <AppText variant="h3" style={{ textAlign: 'center' }}>
        {title}
      </AppText>
      {message ? (
        <AppText variant="small" color={colors.muted} style={{ textAlign: 'center', marginTop: 6, lineHeight: 19 }}>
          {message}
        </AppText>
      ) : null}
      {action ? <View style={{ marginTop: spacing.lg, alignSelf: 'stretch' }}>{action}</View> : null}
    </View>
  );
}

export function LoadingBlock({ label = 'Loading...' }: { label?: string }) {
  return (
    <View style={{ paddingVertical: spacing.xxl, alignItems: 'center' }}>
      <ActivityIndicator color={colors.primary} />
      <AppText variant="small" color={colors.muted} style={{ marginTop: spacing.sm }}>
        {label}
      </AppText>
    </View>
  );
}

export function ErrorBlock({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <Card tone="danger">
      <AppText variant="bodyStrong" color={colors.danger}>
        Something went wrong
      </AppText>
      <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 4 }}>
        {message}
      </AppText>
      {onRetry ? (
        <Button
          label="Try again"
          variant="secondary"
          size="sm"
          onPress={onRetry}
          style={{ marginTop: spacing.md, alignSelf: 'flex-start' }}
          fullWidth={false}
        />
      ) : null}
    </Card>
  );
}

export function KeyValue({
  label,
  value,
  tone,
}: {
  label: string;
  value: string;
  tone?: string;
}) {
  return (
    <View style={{ flexDirection: 'row', justifyContent: 'space-between', paddingVertical: 5 }}>
      <AppText variant="small" color={colors.muted}>
        {label}
      </AppText>
      <AppText variant="bodyStrong" color={tone || colors.ink}>
        {value}
      </AppText>
    </View>
  );
}

export function Row({
  children,
  gap = spacing.sm,
  style,
}: {
  children: React.ReactNode;
  gap?: number;
  style?: ViewStyle;
}) {
  return <View style={[{ flexDirection: 'row', alignItems: 'center', gap }, style]}>{children}</View>;
}

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
}: {
  options: Array<{ value: T; label: string }>;
  value: T;
  onChange: (value: T) => void;
}) {
  return (
    <View style={styles.segmented}>
      {options.map((option) => {
        const selected = option.value === value;
        return (
          <Pressable
            key={option.value}
            onPress={() => onChange(option.value)}
            style={[styles.segment, selected && styles.segmentSelected]}
          >
            <AppText variant="small" color={selected ? colors.white : colors.inkSoft}>
              {option.label}
            </AppText>
          </Pressable>
        );
      })}
    </View>
  );
}

export function Avatar({ label, size = 40 }: { label: string; size?: number }) {
  return (
    <View
      style={{
        width: size,
        height: size,
        borderRadius: size / 2,
        backgroundColor: colors.primarySoft,
        alignItems: 'center',
        justifyContent: 'center',
      }}
    >
      <AppText variant="bodyStrong" color={colors.primary}>
        {label}
      </AppText>
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.surface,
    borderRadius: radius.lg,
    borderWidth: 1,
    borderColor: colors.line,
    padding: spacing.lg,
    marginBottom: spacing.md,
    ...shadow.card,
  },
  sectionHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    marginTop: spacing.sm,
    marginBottom: spacing.md,
  },
  button: {
    borderRadius: radius.md,
    borderWidth: 1,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
  },
  input: {
    borderWidth: 1,
    borderColor: colors.line,
    backgroundColor: colors.surface,
    borderRadius: radius.md,
    paddingHorizontal: 14,
    paddingVertical: 12,
    fontSize: 15,
    color: colors.ink,
  },
  empty: {
    alignItems: 'center',
    padding: spacing.xl,
    backgroundColor: colors.surface,
    borderRadius: radius.lg,
    borderWidth: 1,
    borderColor: colors.line,
  },
  segmented: {
    flexDirection: 'row',
    backgroundColor: colors.surfaceAlt,
    borderRadius: radius.md,
    padding: 3,
    marginBottom: spacing.md,
  },
  segment: {
    flex: 1,
    alignItems: 'center',
    paddingVertical: 8,
    borderRadius: radius.sm,
  },
  segmentSelected: {
    backgroundColor: colors.primary,
  },
});
