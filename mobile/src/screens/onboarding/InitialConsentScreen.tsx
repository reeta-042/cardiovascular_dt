import React, { useState } from 'react';
import { Alert, Pressable, View } from 'react-native';
import { useMutation } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { setConsent } from '../../api/patients';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import { AppText, Button, Card, Screen } from '../../components/ui';
import type { OnboardingStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<OnboardingStackParamList, 'InitialConsent'>;

const policies = [
  { value: 'derived_only', title: 'Derived data only', detail: 'Keep the digital twin outputs. Raw ECG/PPG is discarded after processing.' },
  { value: 'raw_30d', title: 'Raw waveforms - 30 days', detail: 'Keep raw 30-second windows for 30 days, then discard.' },
  { value: 'raw_90d', title: 'Raw waveforms - 90 days', detail: 'Keep raw 30-second windows for 90 days, then discard.' },
  { value: 'raw_1y', title: 'Raw waveforms - 1 year', detail: 'Keep raw 30-second windows for one year for clinical review.' },
];

export function InitialConsentScreen({ navigation }: Props) {
  const user = useAuthStore((s) => s.user);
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
      <View style={{ marginTop: spacing.lg, marginBottom: spacing.lg }}>
        <AppText variant="title">Consent & data retention</AppText>
        <AppText variant="body" color={colors.muted} style={{ marginTop: 6, lineHeight: 22 }}>
          CardioTwin turns your ECG and PPG into a cardiovascular digital twin. Choose how long raw waveforms are
          kept. You can change this later in Profile.
        </AppText>
      </View>

      {policies.map((item) => {
        const selected = policy === item.value;
        return (
          <Pressable
            key={item.value}
            onPress={() => setPolicy(item.value)}
            style={{
              backgroundColor: selected ? colors.primarySoft : colors.surface,
              borderColor: selected ? colors.primary : colors.line,
              borderWidth: 1.5,
              borderRadius: radius.md,
              padding: spacing.lg,
              marginBottom: spacing.sm,
            }}
          >
            <View style={{ flexDirection: 'row', alignItems: 'center' }}>
              <View
                style={{
                  width: 18,
                  height: 18,
                  borderRadius: 9,
                  borderWidth: 2,
                  borderColor: selected ? colors.primary : colors.line,
                  alignItems: 'center',
                  justifyContent: 'center',
                  marginRight: spacing.md,
                }}
              >
                {selected ? <View style={{ width: 8, height: 8, borderRadius: 4, backgroundColor: colors.primary }} /> : null}
              </View>
              <AppText variant="bodyStrong" color={selected ? colors.primary : colors.ink}>
                {item.title}
              </AppText>
            </View>
            <AppText variant="small" color={colors.muted} style={{ marginTop: 6, marginLeft: 30, lineHeight: 19 }}>
              {item.detail}
            </AppText>
          </Pressable>
        );
      })}

      <Card tone="flat" style={{ marginTop: spacing.md }}>
        <AppText variant="small" color={colors.inkSoft} style={{ lineHeight: 20 }}>
          By continuing you consent to processing of your wearable and clinic data for digital-twin estimation. This
          is decision support, not a diagnosis. You can withdraw consent at any time.
        </AppText>
      </Card>

      <Button
        label="Grant consent & continue"
        onPress={() => mutation.mutate()}
        loading={mutation.isPending}
        style={{ marginTop: spacing.md }}
      />
      <Button label="Go back" variant="ghost" onPress={() => navigation.goBack()} />
    </Screen>
  );
}
