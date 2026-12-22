import React, { useState } from 'react';
import { Alert, Platform, Pressable, View } from 'react-native';
import { File, Paths } from 'expo-file-system';
import * as Sharing from 'expo-sharing';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { listSessions, revokeSession } from '../../api/auth';
import { createAccessGrant, deleteAccessGrant, exportPatient, getPatient, listAccessGrants, setConsent } from '../../api/patients';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Button, Card, Chip, Screen, SectionHeader, TextField } from '../../components/ui';
import { formatDateTime, initials, titleCase } from '../../lib/format';
import type { ProfileStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<ProfileStackParamList, 'Profile'>;

const retentionOptions = [
  { value: 'derived_only', label: 'Derived only' },
  { value: 'raw_30d', label: 'Original 30d' },
  { value: 'raw_90d', label: 'Original 90d' },
  { value: 'raw_1y', label: 'Original 1y' },
];

export function ProfileScreen(_props: Props) {
  const user = useAuthStore((s) => s.user);
  const patientId = useAuthStore((s) => s.patientId);
  const activeHospitalId = useAuthStore((s) => s.activeHospitalId);
  const activeHospital = user?.memberships.find((m) => m.hospital_id === activeHospitalId);
  const signOut = useAuthStore((s) => s.signOut);
  const queryClient = useQueryClient();
  const confirmSignOut = () =>
    Alert.alert('Sign out?', 'You can sign in again at any time.', [
      { text: 'Cancel', style: 'cancel' },
      { text: 'Sign out', style: 'destructive', onPress: () => void signOut() },
    ]);

  const isPatient = user?.account_type === 'patient';
  const [retentionOverride, setRetentionOverride] = useState<string | null>(null);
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
  const retention = retentionOverride ?? consent.policy;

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
    onSuccess: async (data) => {
      const json = JSON.stringify(data, null, 2);
      const summary =
        'Exported ' +
        String((data.records as unknown[])?.length || 0) +
        ' records and ' +
        String((data.observations as unknown[])?.length || 0) +
        ' observations (' +
        Math.max(1, Math.round(json.length / 1024)) +
        ' KB).';
      if (Platform.OS === 'web') {
        const blob = new Blob([json], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url;
        link.download = 'cardiosynx_health_export.json';
        link.click();
        URL.revokeObjectURL(url);
        Alert.alert('Export downloaded', summary);
        return;
      }
      const file = new File(Paths.cache, 'cardiosynx_health_export.json');
      file.create({ overwrite: true, intermediates: true });
      await file.write(json);
      if (await Sharing.isAvailableAsync()) {
        await Sharing.shareAsync(file.uri, {
          mimeType: 'application/json',
          UTI: 'public.json',
          dialogTitle: 'Export Health Data',
        });
      } else {
        Alert.alert('Export ready', summary);
      }
    },
    onError: (err) => Alert.alert('Export failed', err instanceof ApiError ? err.message : 'Try again.'),
  });

  return (
    <Screen>
      <View
        style={{
          backgroundColor: colors.panel,
          borderRadius: radius.xxl,
          borderWidth: 1,
          borderColor: colors.panelLine,
          padding: spacing.xl,
          marginTop: spacing.xs,
          marginBottom: spacing.lg,
        }}
      >
        <View style={{ flexDirection: 'row', alignItems: 'center' }}>
          <View
            style={{
              width: 58,
              height: 58,
              borderRadius: 29,
              backgroundColor: colors.primary,
              alignItems: 'center',
              justifyContent: 'center',
              marginRight: spacing.md,
            }}
          >
            <AppText variant="h3" color={colors.white}>
              {initials(user?.full_name || user?.email)}
            </AppText>
          </View>
          <View style={{ flex: 1 }}>
            <AppText
              style={{
                fontFamily: fonts.serif,
                fontSize: 27,
                lineHeight: 30,
                letterSpacing: -0.3,
                color: colors.cream,
              }}
              numberOfLines={1}
            >
              {user?.full_name || 'CardioSynX user'}
            </AppText>
            <AppText variant="micro" color="rgba(244,239,230,0.5)" style={{ marginTop: 3 }}>
              {user?.email}
            </AppText>
          </View>
        </View>

        <View style={{ flexDirection: 'row', flexWrap: 'wrap', marginTop: spacing.lg, gap: spacing.sm }}>
          <DarkChip label={isPatient ? 'Patient' : titleCase(activeHospital?.role || 'staff')} />
          <DarkChip label={activeHospital?.hospital_name || 'No hospital linked'} muted />
        </View>

        {user?.memberships && user.memberships.length > 0 ? (
          <View style={{ marginTop: spacing.lg, paddingTop: spacing.md, borderTopWidth: 1, borderTopColor: colors.panelLine }}>
            {user.memberships.map((membership, index) => (
              <View
                key={membership.hospital_id}
                style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'baseline', marginTop: index === 0 ? 0 : 8 }}
              >
                <AppText variant="small" color="rgba(244,239,230,0.62)" numberOfLines={1} style={{ flex: 1, paddingRight: spacing.sm }}>
                  {membership.hospital_name || membership.hospital_id.slice(0, 8)}
                </AppText>
                <AppText variant="micro" color="rgba(244,239,230,0.4)">
                  {titleCase(membership.role)}
                </AppText>
              </View>
            ))}
          </View>
        ) : null}
      </View>

      {isPatient && patientId ? (
        <>
          <SectionHeader kicker="Privacy" title="Consent & retention" subtitle={'Current status: ' + titleCase(consent.status)} />
          <Card>
            <AppText variant="kicker" color={colors.muted} style={{ marginBottom: 10 }}>
              Original recordings
            </AppText>
            <View style={{ flexDirection: 'row', flexWrap: 'wrap' }}>
              {retentionOptions.map((option) => (
                <Chip
                  key={option.value}
                  label={option.label}
                  selected={retention === option.value}
                  onPress={() => setRetentionOverride(option.value)}
                />
              ))}
            </View>
            <Button label="Save consent settings" onPress={() => consentMutation.mutate()} loading={consentMutation.isPending} style={{ marginTop: spacing.sm }} />
            <AppText variant="micro" color={colors.muted} style={{ marginTop: spacing.sm }}>
              Current policy: {consent.policy}. Consent status: {consent.status}.
            </AppText>
          </Card>

          <SectionHeader kicker="Access" title="Caregiver & external" subtitle="Grants let another account read or write your data" />
          <Card>
            {grantsQuery.data?.grants.map((grant) => (
              <View key={grant.grant_id} style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingVertical: 8, borderBottomWidth: 1, borderBottomColor: colors.line }}>
                <View style={{ flex: 1 }}>
                  <AppText variant="bodyStrong">{grant.grantee_email || grant.grantee_user_id.slice(0, 8)}</AppText>
                  <AppText variant="micro" color={colors.muted} style={{ marginTop: 2 }}>
                    {titleCase(grant.scope)} access
                  </AppText>
                </View>
                <Pressable
                  hitSlop={8}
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
              containerStyle={{ marginTop: spacing.md }}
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

          <SectionHeader kicker="Portability" title="Your data" />
          <Card>
            <Button label="Export my health data" variant="secondary" onPress={() => exportMutation.mutate()} loading={exportMutation.isPending} />
            <AppText variant="micro" color={colors.muted} style={{ marginTop: spacing.sm, lineHeight: 15 }}>
              Exports your profile, records, readings, twin summary and report as one file.
            </AppText>
          </Card>
        </>
      ) : null}

      <SectionHeader kicker="Security" title="Active sessions" subtitle="Revoke any device you do not recognise" />
      <Card>
        {sessionsQuery.data?.sessions.map((session, index) => (
          <View
            key={session.id}
            style={{
              flexDirection: 'row',
              alignItems: 'center',
              justifyContent: 'space-between',
              paddingVertical: 9,
              borderTopWidth: index === 0 ? 0 : 1,
              borderTopColor: colors.line,
            }}
          >
            <View style={{ flex: 1, paddingRight: spacing.sm }}>
              <AppText variant="bodyStrong">{session.device_metadata?.device_name ? String(session.device_metadata.device_name) : 'CardioSynX device'}</AppText>
              <AppText variant="micro" color={colors.muted} style={{ marginTop: 2 }}>
                Issued {formatDateTime(session.issued_at)} · {session.active ? 'active' : 'inactive'}
              </AppText>
            </View>
            {session.active ? (
              <Pressable
                hitSlop={8}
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

      <Button label="Sign out" variant="secondary" onPress={confirmSignOut} style={{ marginTop: spacing.lg }} />
      <AppText variant="micro" color={colors.mutedLight} style={{ textAlign: 'center', marginTop: spacing.md }}>
        CardioSynX mobile · Clinical decision support only.
      </AppText>
    </Screen>
  );
}

function DarkChip({ label, muted }: { label: string; muted?: boolean }) {
  return (
    <View
      style={{
        borderRadius: radius.pill,
        borderWidth: 1,
        borderColor: muted ? 'rgba(244,239,230,0.16)' : 'rgba(244,239,230,0.3)',
        backgroundColor: muted ? 'transparent' : 'rgba(244,239,230,0.08)',
        paddingHorizontal: 11,
        paddingVertical: 5,
      }}
    >
      <AppText variant="micro" color={muted ? 'rgba(244,239,230,0.48)' : colors.cream}>
        {label}
      </AppText>
    </View>
  );
}
