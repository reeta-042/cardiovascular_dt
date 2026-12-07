import React from 'react';
import { KeyboardAvoidingView, Platform, ScrollView, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { LinearGradient } from 'expo-linear-gradient';
import { colors, spacing } from '../theme';
import { AppText } from './ui';
import { PulseTrace } from './PulseTrace';

/**
 * Auth sheet: an ink instrument header with the pulse trace, then a porcelain
 * form sheet that slides over it. Same frame for sign in, register and reset.
 */
export function AuthLayout({
  eyebrow,
  title,
  accent,
  subtitle,
  children,
  footer,
}: {
  eyebrow: string;
  title: string;
  accent?: string;
  subtitle: string;
  children: React.ReactNode;
  footer?: React.ReactNode;
}) {
  return (
    <SafeAreaView style={{ flex: 1, backgroundColor: colors.panel }} edges={['top', 'left', 'right']}>
      <KeyboardAvoidingView style={{ flex: 1 }} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
        <ScrollView
          style={{ backgroundColor: colors.panel }}
          contentContainerStyle={{ flexGrow: 1, backgroundColor: colors.panel }}
          keyboardShouldPersistTaps="handled"
          showsVerticalScrollIndicator={false}
        >
          <View style={{ paddingHorizontal: spacing.xl, paddingTop: spacing.md }}>
            <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
              <View style={{ flexDirection: 'row', alignItems: 'center' }}>
                <View style={{ width: 7, height: 7, borderRadius: 4, backgroundColor: colors.primary }} />
                <AppText variant="h3" color={colors.cream} style={{ marginLeft: 9, letterSpacing: -0.2 }}>
                  CardioTwin
                </AppText>
              </View>
              <AppText variant="kicker" color="rgba(244,239,230,0.4)">
                {eyebrow}
              </AppText>
            </View>

            <View style={{ marginTop: spacing.xxl }}>
              <AppText
                style={{
                  fontFamily: 'InstrumentSerif_400Regular',
                  fontSize: 46,
                  lineHeight: 48,
                  letterSpacing: -0.8,
                  color: colors.cream,
                }}
              >
                {title}
                {accent ? (
                  <AppText
                    style={{
                      fontFamily: 'InstrumentSerif_400Regular_Italic',
                      fontSize: 46,
                      lineHeight: 48,
                      letterSpacing: -0.8,
                      color: colors.primary,
                    }}
                  >
                    {' ' + accent}
                  </AppText>
                ) : null}
              </AppText>
              <AppText variant="small" color="rgba(244,239,230,0.58)" style={{ marginTop: 12, maxWidth: 300, lineHeight: 20 }}>
                {subtitle}
              </AppText>
            </View>

            <View style={{ marginTop: spacing.lg, marginHorizontal: -spacing.xs }}>
              <PulseTrace height={56} color={colors.primary} dim="rgba(244,239,230,0.07)" />
            </View>
          </View>

          <View
            style={{
              flexGrow: 1,
              backgroundColor: colors.bg,
              borderTopLeftRadius: 40,
              borderTopRightRadius: 40,
              paddingHorizontal: spacing.xl,
              paddingTop: spacing.xxl,
              paddingBottom: spacing.xxl,
              marginTop: spacing.sm,
            }}
          >
            <LinearGradient
              pointerEvents="none"
              colors={['rgba(232,196,180,0.22)', 'rgba(242,239,232,0)']}
              start={{ x: 1, y: 0 }}
              end={{ x: 0.4, y: 1 }}
              style={{ position: 'absolute', top: 0, left: 0, right: 0, height: 220, borderTopLeftRadius: 40, borderTopRightRadius: 40 }}
            />
            {children}
            {footer ? <View style={{ marginTop: spacing.xl }}>{footer}</View> : null}
            <View style={{ flex: 1 }} />
            <AppText variant="micro" color={colors.mutedLight} style={{ textAlign: 'center', marginTop: spacing.xxl, lineHeight: 15 }}>
              Decision support only. Not a diagnosis or a treatment recommendation.
            </AppText>
          </View>
        </ScrollView>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}
