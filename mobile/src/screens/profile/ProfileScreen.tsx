import React, { useEffect, useState } from 'react';
import { Alert, Pressable, View } from 'react-native';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { listSessions, revokeSession } from '../../api/auth';
import { createAccessGrant, deleteAccessGrant, exportPatient, getPatient, listAccessGrants, setConsent } from '../../api/patients';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import { AppText, Badge, Button, Card, Chip, Divider, KeyValue, Screen, SectionHeader, TextField } from '../../components/ui';
import { formatDateTime, initials, titleCase } from '../../lib/format';
import type { ProfileStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<ProfileStackParamList, 'Profile'>;

const retentionOptions = [
  { value: 'derived_only', label: 'Derived only' },
  { value: 'raw_30d', label: 'Raw 30d' },
  { value: 'raw_90d', label: 'Raw 90d' },
  { value: 'raw_1y', label: 'Raw 1y' },
];

export function ProfileScreen(_props: Props) {
  const user = useAuthStore((s) => s.user);
  const patientId = useAuthStore((s) => s.patientId);
  const activeHospitalId = useAuthStore((s) => s.activeHospitalId);
  const activeHospital = user?.memberships.find((m) => m.hospital_id === activeHospitalId);
  const signOut = useAuthStore((s) => s.signOut);
  const queryClient = useQueryClient();

  const isPatient = user?.account_type === 'patient';
  const [retention, setRetention] = useState<string>('derived_only');
  const [grantEmail, setGrantEmail] = useState('');
  const [grantScope, setGrantScope] = useState<'read' | 'write' | 'full'>('read');

  const patientQuery = useQuery({
    queryKey: ['patient', patientId],
    queryFn: () => getPatient(patientId as string),
    enabled: !!patientId,
  });

  const consent = patientQuery.data
    ? { status: patientQuery.data.consent_status, policy: patientQuery.data.retention_policy }
    : { status: 'unknown', policy: 'derived_only' };

  useEffect(() => {
    if (patientQuery.data?.retention_policy) setRetention(patientQuery.data.retention_policy);
  }, [patientQuery.data?.retention_policy]);

  const sessionsQuery = useQuery({
    queryKey: ['sessions'],
    queryFn: listSessions,
  });

  const grantsQuery = useQuery({
    queryKey: ['access-grants', patientId],
    queryFn: () => listAccessGrants(patientId as string),
    enabled: !!patientId && !!isPatient,
  });

  const consentMutation = useMutation({
    mutationFn: () =>
      setConsent(patientId as string, {
        consent_status: consent.status === 'granted' ? 'granted' : 'granted',
        retention_policy: retention,
        consent_version: 'v1',
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['patient', patientId] });
      Alert.alert('Preferences saved', 'Consent and retention settings were updated.');
    },
    onError: (err) => Alert.alert('Could not save', err instanceof ApiError ? err.message : 'Try again.'),
  });

  const grantMutation = useMutation({
    mutationFn: () => createAccessGrant(patientId as string, { email: grantEmail.trim().toLowerCase(), scope: grantScope }),
    onSuccess: () => {
      setGrantEmail('');
      void queryClient.invalidateQueries({ queryKey: ['access-grants', patientId] });
    },
    onError: (err) => Alert.alert('Could not add grant', err instanceof ApiError ? err.message : 'Try again.'),
  });

  const exportMutation = useMutation({
    mutationFn: () => exportPatient(patientId as string),
    onSuccess: (data) => {
      const size = JSON.stringify(data).length;
      Alert.alert('Export ready', 'cardiotwin-export-v1 contains ' + String((data.records as unknown[])?.length || 0) + ' records and ' + String((data.observations as unknown[])?.length || 0) + ' observations (' + Math.round(size / 1024) + ' KB).');
    },
    onError: (err) => Alert.alert('Export failed', err instanceof ApiError ? err.message : 'Try again.'),
  });

  return (
    <Screen>
      <Card>
        <View style={{ flexDirection: 'row', alignItems: 'center' }}>
          <View
            style={{
              width: 54,
              height: 54,
              borderRadius: 27,
              backgroundColor: colors.primary,
              alignItems: 'center',
              justifyContent: 'center',
              marginRight: spacing.md,
            }}
          >
            <AppText variant="h2" color={colors.white}>
              {initials(user?.full_name || user?.email)}
            </AppText>
          </View>
          <View style={{ flex: 1 }}>
            <AppText variant="h2">{user?.full_name || 'CardioTwin user'}</AppText>
            <AppText variant="small" color={colors.muted}>
              {user?.email}
            </AppText>
          </View>
        </View>
        <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.md }}>
          <Badge label={isPatient ? 'Patient' : titleCase(activeHospital?.role || 'staff')} tone="primary" dot />
          <Badge label={activeHospital?.hospital_name || 'No hospital linked'} tone="default" />
        </View>
      </Card>

      {user?.memberships && user.memberships.length > 0 ? (
        <>
          <SectionHeader title="Hospital memberships" />
          <Card>
            {user.memberships.map((membership) => (
              <View key={membership.hospital_id}>
                <KeyValue label={membership.hospital_name || membership.hospital_id.slice(0, 8)} value={titleCase(membership.role)} />
                <Divider />
              </View>
            ))}
          </Card>
        </>
      ) : null}

      {isPatient && patientId ? (
        <>
          <SectionHeader title="Consent & retention" subtitle={'Current status: ' + titleCase(consent.status)} />
          <Card>
            <AppText variant="small" color={colors.inkSoft} style={{ marginBottom: spacing.sm }}>
              Raw waveform retention
            </AppText>
            <View style={{ flexDirection: 'row', flexWrap: 'wrap' }}>
              {retentionOptions.map((option) => (
                <Chip
                  key={option.value}
                  label={option.label}
                  selected={(retention || consent.policy) === option.value}
                  onPress={() => setRetention(option.value)}
                />
              ))}
            </View>
            <Button label="Save consent settings" onPress={() => consentMutation.mutate()} loading={consentMutation.isPending} style={{ marginTop: spacing.sm }} />
            <AppText variant="tiny" color={colors.muted} style={{ marginTop: spacing.sm }}>
              Current policy: {consent.policy}. Consent status: {consent.status}.
            </AppText>
          </Card>

          <SectionHeader title="Caregiver & external access" subtitle="Grants let another account read or write your data" />
          <Card>
            {grantsQuery.data?.grants.map((grant) => (
              <View key={grant.grant_id} style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingVertical: 6 }}>
                <View style={{ flex: 1 }}>
                  <AppText variant="bodyStrong">{grant.grantee_email || grant.grantee_user_id.slice(0, 8)}</AppText>
                  <AppText variant="tiny" color={colors.muted}>
                    {titleCase(grant.scope)} access
                  </AppText>
                </View>
                <Pressable
                  onPress={() =>
                    deleteAccessGrant(patientId, grant.grant_id).then(() =>
                      queryClient.invalidateQueries({ queryKey: ['access-grants', patientId] }),
                    )
                  }
                >
                  <AppText variant="small" color={colors.danger}>
                    Revoke
                  </AppText>
                </Pressable>
              </View>
            ))}
            {grantsQuery.data?.grants.length === 0 ? (
              <AppText variant="small" color={colors.muted} style={{ marginBottom: spacing.sm }}>
                No external access grants.
              </AppText>
            ) : null}
            <TextField
              label="Email"
              value={grantEmail}
              onChangeText={setGrantEmail}
              keyboardType="email-address"
              autoCapitalize="none"
              placeholder="caregiver@example.com"
              containerStyle={{ marginTop: spacing.sm }}
            />
            <View style={{ flexDirection: 'row' }}>
              {(['read', 'write', 'full'] as const).map((scope) => (
                <Chip key={scope} label={titleCase(scope)} selected={grantScope === scope} onPress={() => setGrantScope(scope)} />
              ))}
            </View>
            <Button
              label="Add access grant"
              variant="secondary"
              onPress={() => grantMutation.mutate()}
              loading={grantMutation.isPending}
              disabled={!grantEmail.includes('@')}
            />
          </Card>

          <SectionHeader title="Your data" />
          <Card>
            <Button label="Export my health data (JSON)" variant="secondary" onPress={() => exportMutation.mutate()} loading={exportMutation.isPending} />
            <AppText variant="tiny" color={colors.muted} style={{ marginTop: spacing.sm }}>
              Exports the cardiotwin-export-v1 bundle: demographics, records, observations, twin state and report.
            </AppText>
          </Card>
        </>
      ) : null}

      <SectionHeader title="Active sessions" subtitle="Revoke any device you do not recognise" />
      <Card>
        {sessionsQuery.data?.sessions.map((session) => (
          <View key={session.id} style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingVertical: 7 }}>
            <View style={{ flex: 1 }}>
              <AppText variant="bodyStrong">{session.device_metadata?.device_name ? String(session.device_metadata.device_name) : 'CardioTwin device'}</AppText>
              <AppText variant="tiny" color={colors.muted}>
                Issued {formatDateTime(session.issued_at)} | {session.active ? 'active' : 'inactive'}
              </AppText>
            </View>
            {session.active ? (
              <Pressable
                onPress={() =>
                  revokeSession(session.id).then(() => queryClient.invalidateQueries({ queryKey: ['sessions'] }))
                }
              >
                <AppText variant="small" color={colors.danger}>
                  Revoke
                </AppText>
              </Pressable>
            ) : null}
          </View>
        ))}
        {sessionsQuery.data?.sessions.length === 0 ? (
          <AppText variant="small" color={colors.muted}>
            No sessions returned.
          </AppText>
        ) : null}
      </Card>

      <Button label="Sign out" variant="danger" onPress={() => signOut()} style={{ marginTop: spacing.lg }} />
      <AppText variant="tiny" color={colors.muted} style={{ textAlign: 'center', marginTop: spacing.md }}>
        CardioTwin mobile - Expo preview build. Clinical decision support only.
      </AppText>
    </Screen>
  );
}
