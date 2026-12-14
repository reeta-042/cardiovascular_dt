import React, { useState } from 'react';
import { Alert, Pressable, View } from 'react-native';
import { useMutation } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { setConsent } from '../../api/patients';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Button, Screen } from '../../components/ui';
import { OnboardingHeader } from '../../components/OnboardingHeader';
import type { OnboardingStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<OnboardingStackParamList, 'InitialConsent'>;

const policies = [
  { value: 'derived_only', title: 'Twin results only', detail: 'Keep your twin results. The original 30-second recording is deleted after processing.' },
  { value: 'raw_30d', title: 'Original recording · 30 days', detail: 'Keep the 30-second heart and pulse recording for 30 days, then delete it.' },
  { value: 'raw_90d', title: 'Original recording · 90 days', detail: 'Keep the 30-second heart and pulse recording for 90 days, then delete it.' },
  { value: 'raw_1y', title: 'Original recording · 1 year', detail: 'Keep the 30-second heart and pulse recording for one year for clinical review.' },
];

export function InitialConsentScreen({ navigation }: Props) {
  const patientId = useAuthStore((s) => s.patientId);
  const refreshUser = useAuthStore((s) => s.refreshUser);
  const [policy, setPolicy] = useState('derived_only');

  const mutation = useMutation({
    mutationFn: () =>
      setConsent(patientId as string, {
        consent_status: 'granted',
        retention_policy: policy,
        consent_version: 'v1',
      }),
    onSuccess: async () => {
      await refreshUser();
    },
    onError: (err) => {
      Alert.alert('Consent could not be saved', err instanceof ApiError ? err.message : 'Check your connection.');
    },
  });

  return (
    <Screen>
      <OnboardingHeader step={2} total={2} onBack={() => navigation.goBack()} />

      <View style={{ marginTop: spacing.xxl, marginBottom: spacing.xl }}>
        <AppText variant="display">
          Your data,{'\n'}
          <AppText
            style={{
              fontFamily: fonts.serifItalic,
              fontSize: 40,
              lineHeight: 44,
              letterSpacing: -0.6,
              color: colors.primary,
            }}
          >
            your terms.
          </AppText>
        </AppText>
        <AppText variant="body" color={colors.muted} style={{ marginTop: 12, lineHeight: 22, maxWidth: 330 }}>
          CardioSynX turns a heart-signal and pulse recording into your cardiovascular twin. Choose how long the original recording is kept. You can
          change this later in Profile.
        </AppText>
      </View>

      <View style={{ flexDirection: 'row', alignItems: 'baseline', justifyContent: 'space-between', marginBottom: spacing.sm }}>
        <AppText variant="kicker" color={colors.muted}>
          Recording retention
        </AppText>
        <AppText variant="micro" color={colors.mutedLight}>
          Required
        </AppText>
      </View>

      {policies.map((item, index) => {
        const selected = policy === item.value;
        return (
          <Pressable
            key={item.value}
            onPress={() => setPolicy(item.value)}
            style={({ pressed }) => ({
              backgroundColor: selected ? colors.ink : colors.surface,
              borderColor: selected ? colors.ink : colors.line,
              borderWidth: 1,
              borderRadius: radius.xl,
              padding: spacing.lg,
              marginBottom: spacing.sm,
              opacity: pressed ? 0.82 : 1,
            })}
          >
            <View style={{ flexDirection: 'row', alignItems: 'center' }}>
              <View
                style={{
                  width: 22,
                  height: 22,
                  borderRadius: 11,
                  borderWidth: 1,
                  borderColor: selected ? 'rgba(244,239,230,0.32)' : colors.lineStrong,
                  alignItems: 'center',
                  justifyContent: 'center',
                  marginRight: spacing.md,
                }}
              >
                {selected ? <View style={{ width: 8, height: 8, borderRadius: 4, backgroundColor: colors.primary }} /> : null}
              </View>
              <AppText variant="bodyStrong" color={selected ? colors.cream : colors.ink} style={{ flex: 1 }}>
                {item.title}
              </AppText>
              <AppText variant="micro" color={selected ? 'rgba(244,239,230,0.4)' : colors.mutedLight}>
                {String(index + 1).padStart(2, '0')}
              </AppText>
            </View>
            <AppText
              variant="small"
              color={selected ? 'rgba(244,239,230,0.6)' : colors.muted}
              style={{ marginTop: 7, marginLeft: 34, lineHeight: 19 }}
            >
              {item.detail}
            </AppText>
          </Pressable>
        );
      })}

      <View style={{ flexDirection: 'row', alignItems: 'flex-start', marginTop: spacing.md, paddingHorizontal: spacing.xs }}>
        <View style={{ width: 4, height: 4, borderRadius: 2, backgroundColor: colors.primary, marginTop: 7, marginRight: 9 }} />
        <AppText variant="micro" color={colors.muted} style={{ flex: 1, lineHeight: 16 }}>
          By continuing you consent to processing of your wearable and clinic data for digital-twin estimation. This
          is decision support, not a diagnosis. You can withdraw consent at any time.
        </AppText>
      </View>

      <Button
        label="Grant consent & continue"
        onPress={() => mutation.mutate()}
        loading={mutation.isPending}
        style={{ marginTop: spacing.lg }}
      />
      <Button label="Go back" variant="ghost" onPress={() => navigation.goBack()} />
    </Screen>
  );
}
