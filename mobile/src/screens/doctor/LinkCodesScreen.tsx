import React, { useState } from 'react';
import { Alert, Share, View } from 'react-native';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import QRCode from 'react-native-qrcode-svg';
import { createLinkCode, listLinkCodes, revokeLinkCode } from '../../api/hospitals';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, spacing } from '../../theme';
import { AppText, Badge, Button, Card, EmptyState, ErrorBlock, KeyValue, LoadingBlock, Screen, SectionHeader, TextField } from '../../components/ui';
import { formatDate, formatDateTime } from '../../lib/format';
import type { ToolsStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<ToolsStackParamList, 'LinkCodes'>;

export function LinkCodesScreen({ navigation }: Props) {
  const user = useAuthStore((s) => s.user);
  const activeHospitalId = useAuthStore((s) => s.activeHospitalId);
  const queryClient = useQueryClient();
  const [maxUses, setMaxUses] = useState('1');
  const [ttlDays, setTtlDays] = useState('7');
  const [created, setCreated] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const query = useQuery({
    queryKey: ['link-codes', activeHospitalId],
    queryFn: () => listLinkCodes(activeHospitalId as string),
    enabled: !!activeHospitalId,
  });

  const createMutation = useMutation({
    mutationFn: () =>
      createLinkCode(activeHospitalId as string, {
        doctor_id: user?.id,
        max_uses: Number(maxUses) || 1,
        ttl_days: Number(ttlDays) || 7,
      }),
    onSuccess: (data) => {
      setCreated(data);
      setError(null);
      void queryClient.invalidateQueries({ queryKey: ['link-codes', activeHospitalId] });
    },
    onError: (err) => setError(err instanceof ApiError ? err.message : 'Could not create a code.'),
  });

  const revokeMutation = useMutation({
    mutationFn: (codeId: string) => revokeLinkCode(activeHospitalId as string, codeId),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['link-codes', activeHospitalId] }),
    onError: (err) => Alert.alert('Could not revoke', err instanceof ApiError ? err.message : 'Try again.'),
  });

  const shareCode = async (code: string, payload: string) => {
    await Share.share({
      message: 'Link your CardioSynX hospital: ' + code + '\nOr open: ' + payload,
      title: 'CardioSynX hospital link',
    });
  };

  return (
    <Screen refreshing={query.isFetching} onRefresh={() => query.refetch()}>
      <View style={{ flexDirection: 'row', gap: spacing.sm, marginBottom: spacing.md }}>
        <Button
          label="Manage devices"
          size="sm"
          fullWidth={false}
          style={{ flex: 1 }}
          onPress={() => navigation.navigate('DevicesAdmin')}
        />
        <Button
          label="Hospital settings"
          variant="secondary"
          size="sm"
          fullWidth={false}
          style={{ flex: 1 }}
          onPress={() => navigation.navigate('HospitalManagement')}
        />
      </View>

      <Card>
        <AppText variant="h3">Create a hospital link code</AppText>
        <AppText variant="small" color={colors.muted} style={{ marginTop: 4, marginBottom: spacing.md }}>
          Patients scan the QR code or type the CT-XXXXXX code when joining the clinic.
        </AppText>
        <View style={{ flexDirection: 'row', gap: spacing.sm }}>
          <TextField label="Max uses" value={maxUses} onChangeText={setMaxUses} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
          <TextField label="TTL (days)" value={ttlDays} onChangeText={setTtlDays} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
        </View>
        {error ? (
          <AppText variant="small" color={colors.danger} style={{ marginBottom: spacing.sm }}>
            {error}
          </AppText>
        ) : null}
        <Button label="Generate link code" onPress={() => createMutation.mutate()} loading={createMutation.isPending} />
      </Card>

      {created ? (
        <Card tone="primary">
          <AppText variant="tiny" color={colors.primary} style={{ textTransform: 'uppercase' }}>
            New link code
          </AppText>
          <AppText variant="hero" color={colors.primaryDark} style={{ marginVertical: spacing.sm }}>
            {created.code}
          </AppText>
          {created.qr_payload ? (
            <View style={{ alignItems: 'center', marginBottom: spacing.md }}>
              <View style={{ backgroundColor: colors.white, padding: 14, borderRadius: 18 }}>
                <QRCode value={String(created.qr_payload)} size={176} color={colors.ink} backgroundColor={colors.white} quietZone={4} />
              </View>
              <AppText variant="micro" color={colors.muted} style={{ marginTop: 8 }}>
                Scan with the patient app during onboarding
              </AppText>
            </View>
          ) : null}
          <AppText variant="tiny" color={colors.muted}>
            Expires {formatDate(created.expires_at)} | max uses {created.max_uses}
          </AppText>
          <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.md }}>
            <Button label="Share" onPress={() => shareCode(created.code, created.qr_payload)} fullWidth={false} style={{ flex: 1 }} />
            <Button
              label="Copy payload"
              variant="secondary"
              onPress={() => Share.share({ message: created.qr_payload })}
              fullWidth={false}
              style={{ flex: 1 }}
            />
          </View>
          <AppText variant="tiny" color={colors.muted} style={{ marginTop: spacing.sm }}>
            {created.qr_payload}
          </AppText>
        </Card>
      ) : null}

      <SectionHeader title="Active codes" subtitle="Newest first" />
      {query.isPending ? <LoadingBlock /> : null}
      {query.isError ? <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} /> : null}
      {query.data && query.data.length === 0 ? (
        <EmptyState title="No link codes" message="Generate a code to onboard a patient." />
      ) : null}
      {query.data?.map((code) => (
        <Card key={code.code_id}>
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
            <AppText variant="h2" color={colors.primaryDark}>
              {code.code}
            </AppText>
            <Badge label={code.revoked_at ? 'revoked' : 'active'} tone={code.revoked_at ? 'danger' : 'success'} dot />
          </View>
          <KeyValue label="Uses" value={String(code.use_count) + ' / ' + String(code.max_uses ?? 'unlimited')} />
          <KeyValue label="Expires" value={formatDateTime(code.expires_at)} />
          <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.sm }}>
            <Button label="Share code" size="sm" variant="secondary" onPress={() => shareCode(code.code, code.qr_payload)} fullWidth={false} style={{ flex: 1 }} />
            {!code.revoked_at ? (
              <Button
                label="Revoke"
                size="sm"
                variant="danger"
                onPress={() => revokeMutation.mutate(code.code_id)}
                loading={revokeMutation.isPending && revokeMutation.variables === code.code_id}
                fullWidth={false}
                style={{ flex: 1 }}
              />
            ) : null}
          </View>
        </Card>
      ))}
    </Screen>
  );
}
