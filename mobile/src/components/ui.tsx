import React, { useState } from 'react';
import {
  ActivityIndicator,
  Animated,
  KeyboardAvoidingView,
  Pressable,
  Platform,
  RefreshControl,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
  type PressableProps,
  type StyleProp,
  type TextInputProps,
  type TextStyle,
  type ViewStyle,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { colors, radius, shadow, spacing, typography } from '../theme';
import { Ambient } from './Ambient';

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

const AnimatedPressable = Animated.createAnimatedComponent(Pressable) as React.ComponentType<any>;

/** Every tappable surface answers with a small, springy press. */
export function PressableScale({
  children,
  style,
  onPress,
  disabled,
  ...rest
}: PressableProps & { children: React.ReactNode; style?: StyleProp<ViewStyle> }) {
  const [scale] = useState(() => new Animated.Value(1));
  const spring = (value: number) => {
    Animated.spring(scale, {
      toValue: value,
      useNativeDriver: true,
      speed: 42,
      bounciness: 0,
    }).start();
  };
  return (
    <AnimatedPressable
      {...rest}
      disabled={disabled}
      onPress={onPress}
      onPressIn={() => spring(0.972)}
      onPressOut={() => spring(1)}
      style={[style, { transform: [{ scale }] }]}
    >
      {children}
    </AnimatedPressable>
  );
}

export function Screen({
  children,
  scroll = true,
  padded = true,
  refreshing,
  onRefresh,
  style,
  ambient = true,
}: {
  children: React.ReactNode;
  scroll?: boolean;
  padded?: boolean;
  refreshing?: boolean;
  onRefresh?: () => void;
  style?: ViewStyle;
  ambient?: boolean;
}) {
  const content = (
    <View style={[padded && { paddingHorizontal: spacing.lg, paddingTop: spacing.sm }, style]}>
      {children}
    </View>
  );
  return (
    <SafeAreaView style={{ flex: 1, backgroundColor: colors.bg }} edges={['top', 'left', 'right']}>
      {ambient ? <Ambient /> : null}
      <KeyboardAvoidingView style={{ flex: 1 }} behavior={Platform.OS === 'ios' ? 'padding' : 'height'}>
        {scroll ? (
          <ScrollView
            contentContainerStyle={{ paddingBottom: 132 }}
            keyboardShouldPersistTaps="handled"
            showsVerticalScrollIndicator={false}
            refreshControl={
              onRefresh ? (
                <RefreshControl
                  refreshing={!!refreshing}
                  onRefresh={onRefresh}
                  tintColor={colors.ink}
                  colors={[colors.ink]}
                />
              ) : undefined
            }
          >
            {content}
          </ScrollView>
        ) : (
          content
        )}
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}

type CardTone = 'default' | 'primary' | 'danger' | 'accent' | 'flat' | 'ink' | 'cream';

export function Card({
  children,
  style,
  tone = 'default',
}: {
  children: React.ReactNode;
  style?: ViewStyle;
  tone?: CardTone;
}) {
  const tones: Record<CardTone, ViewStyle> = {
    default: { backgroundColor: colors.surface, borderColor: colors.line },
    primary: { backgroundColor: colors.primarySoft, borderColor: '#EFC7CA' },
    danger: { backgroundColor: colors.dangerSoft, borderColor: '#EFC3C8' },
    accent: { backgroundColor: colors.accentSoft, borderColor: '#C5DFDA' },
    flat: { backgroundColor: colors.surfaceAlt, borderColor: colors.line },
    cream: { backgroundColor: '#F8F3EA', borderColor: colors.line },
    ink: { backgroundColor: colors.panel, borderColor: colors.panelLine },
  };
  return (
    <View
      style={[
        styles.card,
        tones[tone],
        tone === 'ink' ? shadow.raised : tone === 'flat' ? undefined : shadow.card,
        style,
      ]}
    >
      {children}
    </View>
  );
}

export function SectionHeader({
  title,
  subtitle,
  action,
  kicker,
}: {
  title: string;
  subtitle?: string;
  action?: React.ReactNode;
  kicker?: string;
}) {
  return (
    <View style={styles.sectionHeader}>
      <View style={{ flex: 1 }}>
        {kicker ? (
          <AppText variant="kicker" color={colors.primary} style={{ marginBottom: 5 }}>
            {kicker}
          </AppText>
        ) : null}
        <AppText variant="h2">{title}</AppText>
        {subtitle ? (
          <AppText variant="small" color={colors.muted} style={{ marginTop: 3, lineHeight: 18 }}>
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
  onDark = false,
  style,
}: {
  label: string;
  onPress?: () => void;
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger' | 'success' | 'light';
  size?: 'sm' | 'md' | 'lg';
  loading?: boolean;
  disabled?: boolean;
  icon?: React.ReactNode;
  fullWidth?: boolean;
  onDark?: boolean;
  style?: ViewStyle;
}) {
  const palette: Record<string, { bg: string; fg: string; border: string; shadow?: ViewStyle }> = {
    primary: { bg: colors.ink, fg: colors.cream, border: colors.ink, shadow: shadow.raised },
    secondary: onDark
      ? { bg: 'rgba(244, 239, 230, 0.08)', fg: colors.cream, border: 'rgba(244, 239, 230, 0.28)' }
      : { bg: 'transparent', fg: colors.ink, border: colors.lineStrong },
    ghost: onDark
      ? { bg: 'transparent', fg: colors.cream, border: 'transparent' }
      : { bg: 'transparent', fg: colors.ink, border: 'transparent' },
    danger: { bg: colors.primary, fg: colors.white, border: colors.primary },
    success: { bg: colors.accent, fg: colors.white, border: colors.accent },
    light: { bg: colors.cream, fg: colors.ink, border: colors.cream },
  };
  const p = palette[variant];
  const heights = { sm: 40, md: 52, lg: 58 };
  const isDisabled = disabled || loading;
  return (
    <PressableScale
      accessibilityRole="button"
      accessibilityLabel={label}
      onPress={isDisabled ? undefined : onPress}
      disabled={isDisabled}
      style={[
        styles.button,
        {
          backgroundColor: p.bg,
          borderColor: p.border,
          height: heights[size],
          opacity: isDisabled ? 0.42 : 1,
          alignSelf: fullWidth ? 'stretch' : 'flex-start',
          paddingHorizontal: size === 'sm' ? 16 : 22,
        },
        p.shadow,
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
            style={{ marginLeft: icon ? spacing.sm : 0, fontSize: size === 'sm' ? 13 : 15, letterSpacing: 0.1 }}
          >
            {label}
          </AppText>
        </>
      )}
    </PressableScale>
  );
}

export function TextField({
  label,
  error,
  helper,
  containerStyle,
  onFocus,
  onBlur,
  ...props
}: TextInputProps & {
  label?: string;
  error?: string | null;
  helper?: string;
  containerStyle?: ViewStyle;
}) {
  const [focused, setFocused] = useState(false);
  return (
    <View style={[{ marginBottom: spacing.md }, containerStyle]}>
      {label ? (
        <AppText variant="kicker" color={focused ? colors.ink : colors.muted} style={{ marginBottom: 7 }}>
          {label}
        </AppText>
      ) : null}
      <TextInput
        {...props}
        placeholderTextColor={colors.mutedLight}
        selectionColor={colors.primary}
        onFocus={(event) => {
          setFocused(true);
          onFocus?.(event);
        }}
        onBlur={(event) => {
          setFocused(false);
          onBlur?.(event);
        }}
        style={[
          styles.input,
          focused && { borderColor: colors.ink },
          error ? { borderColor: colors.danger } : null,
          props.multiline && { height: 112, textAlignVertical: 'top', paddingTop: 14 },
          props.style,
        ]}
      />
      {error ? (
        <AppText variant="small" color={colors.danger} style={{ marginTop: 6 }}>
          {error}
        </AppText>
      ) : helper ? (
        <AppText variant="small" color={colors.muted} style={{ marginTop: 6 }}>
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
    default: { bg: 'transparent', fg: colors.inkSoft },
    danger: { bg: colors.dangerSoft, fg: colors.danger },
    warn: { bg: colors.warnSoft, fg: colors.warn },
    success: { bg: colors.successSoft, fg: colors.success },
    primary: { bg: colors.primarySoft, fg: colors.primaryDark },
  };
  const t = tones[tone];
  return (
    <Pressable
      onPress={onPress}
      accessibilityRole="button"
      style={({ pressed }) => ({
        backgroundColor: selected ? colors.ink : t.bg,
        borderColor: selected ? colors.ink : colors.lineStrong,
        borderWidth: 1,
        borderRadius: radius.pill,
        paddingHorizontal: 14,
        paddingVertical: 8,
        marginRight: spacing.sm,
        marginBottom: spacing.sm,
        opacity: pressed ? 0.82 : 1,
      })}
    >
      <AppText variant="small" color={selected ? colors.cream : t.fg} style={{ fontSize: 12.5 }}>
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
  tone?: 'default' | 'danger' | 'warn' | 'success' | 'primary' | 'accent' | 'ink';
  dot?: boolean;
}) {
  const tones: Record<string, { bg: string; fg: string }> = {
    default: { bg: colors.surfaceSunken, fg: colors.muted },
    danger: { bg: colors.dangerSoft, fg: colors.danger },
    warn: { bg: colors.warnSoft, fg: colors.warn },
    success: { bg: colors.successSoft, fg: colors.success },
    primary: { bg: colors.primarySoft, fg: colors.primaryDark },
    accent: { bg: colors.accentSoft, fg: colors.accentDark },
    ink: { bg: colors.ink, fg: colors.cream },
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
        paddingHorizontal: 10,
        paddingVertical: 4,
      }}
    >
      {dot ? (
        <View style={{ width: 5, height: 5, borderRadius: 3, backgroundColor: t.fg, marginRight: 6 }} />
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
          width: 54,
          height: 54,
          borderRadius: 27,
          backgroundColor: tone === 'danger' ? colors.dangerSoft : colors.ink,
          alignItems: 'center',
          justifyContent: 'center',
          marginBottom: spacing.lg,
        }}
      >
        <AppText variant="title" color={tone === 'danger' ? colors.danger : colors.cream}>
          {tone === 'danger' ? '!' : 'i'}
        </AppText>
      </View>
      <AppText variant="h2" style={{ textAlign: 'center' }}>
        {title}
      </AppText>
      {message ? (
        <AppText variant="small" color={colors.muted} style={{ textAlign: 'center', marginTop: 8, lineHeight: 20 }}>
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
      <ActivityIndicator color={colors.ink} />
      <AppText variant="tiny" color={colors.muted} style={{ marginTop: spacing.sm }}>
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
      <AppText variant="kicker" color={colors.danger}>
        Request failed
      </AppText>
      <AppText variant="h3" style={{ marginTop: 5 }}>
        Something went wrong
      </AppText>
      <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 4, lineHeight: 19 }}>
        {message}
      </AppText>
      {onRetry ? (
        <Button
          label="Try again"
          variant="secondary"
          size="sm"
          onPress={onRetry}
          style={{ marginTop: spacing.md }}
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
    <View style={{ flexDirection: 'row', justifyContent: 'space-between', paddingVertical: 7, alignItems: 'baseline' }}>
      <AppText variant="small" color={colors.muted}>
        {label}
      </AppText>
      <AppText variant="bodyStrong" color={tone || colors.ink} style={{ fontVariant: ['tabular-nums'], fontSize: 14 }}>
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
  options: { value: T; label: string }[];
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
            style={({ pressed }) => [
              styles.segment,
              selected && styles.segmentSelected,
              pressed && { opacity: 0.85 },
            ]}
          >
            <AppText variant="small" color={selected ? colors.cream : colors.inkSoft} style={{ fontSize: 12.5 }}>
              {option.label}
            </AppText>
          </Pressable>
        );
      })}
    </View>
  );
}

export function Avatar({ label, size = 44 }: { label: string; size?: number }) {
  return (
    <View
      style={{
        width: size,
        height: size,
        borderRadius: size / 2,
        backgroundColor: colors.ink,
        alignItems: 'center',
        justifyContent: 'center',
      }}
    >
      <AppText variant="bodyStrong" color={colors.cream} style={{ fontSize: size * 0.34 }}>
        {label}
      </AppText>
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    borderRadius: radius.xl,
    borderWidth: 1,
    padding: 20,
    marginBottom: spacing.md,
  },
  sectionHeader: {
    flexDirection: 'row',
    alignItems: 'flex-end',
    marginTop: spacing.xxl,
    marginBottom: spacing.md,
  },
  button: {
    borderRadius: radius.pill,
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
    paddingHorizontal: 16,
    paddingVertical: 14,
    fontSize: 15,
    fontFamily: typography.body.fontFamily,
    color: colors.ink,
  },
  empty: {
    alignItems: 'center',
    padding: spacing.xxl,
    backgroundColor: colors.surfaceAlt,
    borderRadius: radius.xl,
    borderWidth: 1,
    borderColor: colors.lineStrong,
    borderStyle: 'dashed',
  },
  segmented: {
    flexDirection: 'row',
    backgroundColor: colors.surfaceSunken,
    borderRadius: radius.pill,
    padding: 4,
    marginBottom: spacing.md,
  },
  segment: {
    flex: 1,
    alignItems: 'center',
    paddingVertical: 9,
    borderRadius: radius.pill,
  },
  segmentSelected: {
    backgroundColor: colors.ink,
  },
});
