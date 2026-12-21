import React, { useState } from 'react';
import { Alert, Switch, View } from 'react-native';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import {
  getHospitalSummary,
  getHospitalSettings,
  inviteMember,
  listHospitals,
  listMembers,
  removeMember,
  updateHospitalSettings,
} from '../../api/hospitals';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, spacing } from '../../theme';
import { AppText, Badge, Button, Card, Chip, Divider, EmptyState, ErrorBlock, KeyValue, LoadingBlock, Screen, SectionHeader, TextField } from '../../components/ui';
import { titleCase } from '../../lib/format';
import type { ToolsStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<ToolsStackParamList, 'HospitalManagement'>;

export function HospitalManagementScreen({ navigation }: Props) {
  const activeHospitalId = useAuthStore((s) => s.activeHospitalId);
  const user = useAuthStore((s) => s.user);
  const queryClient = useQueryClient();
  const [rawRetentionOverride, setRawRetentionOverride] = useState<boolean | null>(null);
  const [consentRequiredOverride, setConsentRequiredOverride] = useState<boolean | null>(null);
  const [defaultPolicyOverride, setDefaultPolicyOverride] = useState<string | null>(null);
  const [inviteEmail, setInviteEmail] = useState('');
  const [inviteRole, setInviteRole] = useState('clinician');

  const hospitalsQuery = useQuery({ queryKey: ['hospitals'], queryFn: listHospitals });
  const hospital = hospitalsQuery.data?.find((item) => item.hospital_id === activeHospitalId);
  const isAdmin = hospital?.role === 'hospital_admin' || user?.roles?.includes('hospital_admin');

  const settingsQuery = useQuery({
    queryKey: ['hospital-settings', activeHospitalId],
    queryFn: () => getHospitalSettings(activeHospitalId as string),
    enabled: !!activeHospitalId,
  });
  const summaryQuery = useQuery({
    queryKey: ['hospital-summary', activeHospitalId],
    queryFn: () => getHospitalSummary(activeHospitalId as string),
    enabled: !!activeHospitalId,
  });
  const membersQuery = useQuery({
    queryKey: ['hospital-members', activeHospitalId],
    queryFn: () => listMembers(activeHospitalId as string),
    enabled: !!activeHospitalId,
  });

  const settings = settingsQuery.data as
    | { raw_retention_enabled?: unknown; consent_required?: unknown; default_retention_policy?: unknown }
    | undefined;
  const rawRetention =
    rawRetentionOverride ?? (typeof settings?.raw_retention_enabled === 'boolean' ? settings.raw_retention_enabled : false);
  const consentRequired =
    consentRequiredOverride ?? (typeof settings?.consent_required === 'boolean' ? settings.consent_required : true);
  const defaultPolicy =
    defaultPolicyOverride ??
    (typeof settings?.default_retention_policy === 'string' ? settings.default_retention_policy : 'derived_only');

  const saveSettings = useMutation({
    mutationFn: () =>
      updateHospitalSettings(activeHospitalId as string, {
        raw_retention_enabled: rawRetention,
        consent_required: consentRequired,
        default_retention_policy: defaultPolicy,
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['hospital-settings', activeHospitalId] });
      Alert.alert('Settings saved');
    },
    onError: (err) => Alert.alert('Could not save', err instanceof ApiError ? err.message : 'Admin role required.'),
  });

  const inviteMutation = useMutation({
    mutationFn: () => inviteMember(activeHospitalId as string, { email: inviteEmail.trim().toLowerCase(), role: inviteRole }),
    onSuccess: () => {
      setInviteEmail('');
      void queryClient.invalidateQueries({ queryKey: ['hospital-members', activeHospitalId] });
      Alert.alert('Invitation created');
    },
    onError: (err) => Alert.alert('Could not invite', err instanceof ApiError ? err.message : 'Admin role required.'),
  });

  const removeMutation = useMutation({
    mutationFn: (userId: string) => removeMember(activeHospitalId as string, userId),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['hospital-members', activeHospitalId] }),
    onError: (err) => Alert.alert('Could not remove member', err instanceof ApiError ? err.message : 'Try again.'),
  });

  if (!activeHospitalId) {
    return (
      <Screen>
        <EmptyState title="No hospital selected" message="Join a hospital workspace to manage settings." />
      </Screen>
    );
  }

  return (
    <Screen refreshing={settingsQuery.isFetching} onRefresh={() => { void settingsQuery.refetch(); void membersQuery.refetch(); }}>
      <Card>
        <AppText variant="h2">{hospital?.name || 'Hospital workspace'}</AppText>
        <AppText variant="tiny" color={colors.muted} style={{ marginTop: 3 }}>
          {activeHospitalId}
        </AppText>
        <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.sm }}>
          <Badge label={titleCase(hospital?.role || 'staff')} tone="primary" dot />
          <Badge label={hospital?.status || 'active'} tone="success" />
        </View>
        <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.md }}>
          <Button
            label="Manage devices"
            size="sm"
            fullWidth={false}
            style={{ flex: 1 }}
            onPress={() => navigation.navigate('DevicesAdmin')}
          />
          <Button
            label="Link codes"
            variant="secondary"
            size="sm"
            fullWidth={false}
            style={{ flex: 1 }}
            onPress={() => navigation.navigate('LinkCodes')}
          />
        </View>
      </Card>

      <SectionHeader title="Workspace summary" />
      <Card>
        {summaryQuery.isPending ? <LoadingBlock /> : null}
        {summaryQuery.isError ? <ErrorBlock message={(summaryQuery.error as Error).message} onRetry={() => summaryQuery.refetch()} /> : null}
        {summaryQuery.data
          ? Object.entries(summaryQuery.data).slice(0, 10).map(([key, value]) => (
              <KeyValue key={key} label={titleCase(key)} value={typeof value === 'object' ? JSON.stringify(value) : String(value)} />
            ))
          : null}
      </Card>

      <SectionHeader title="Privacy & retention" subtitle={isAdmin ? 'Hospital-wide defaults' : 'Read-only for your role'} />
      <Card>
        {settingsQuery.isPending ? <LoadingBlock /> : null}
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', paddingVertical: 6 }}>
          <View style={{ flex: 1, paddingRight: spacing.md }}>
            <AppText variant="body">Original recording retention</AppText>
            <AppText variant="tiny" color={colors.muted}>
              Allow storing original heart and pulse recordings with patient consent.
            </AppText>
          </View>
          <Switch value={rawRetention} onValueChange={setRawRetentionOverride} disabled={!isAdmin} trackColor={{ true: colors.primary }} />
        </View>
        <Divider />
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', paddingVertical: 6 }}>
          <View style={{ flex: 1, paddingRight: spacing.md }}>
            <AppText variant="body">Consent required</AppText>
            <AppText variant="tiny" color={colors.muted}>
              Require explicit consent before processing patient recordings.
            </AppText>
          </View>
          <Switch value={consentRequired} onValueChange={setConsentRequiredOverride} disabled={!isAdmin} trackColor={{ true: colors.primary }} />
        </View>
        <Divider style={{ marginVertical: spacing.sm }} />
        <AppText variant="small" color={colors.inkSoft} style={{ marginBottom: 6 }}>
          Default retention policy
        </AppText>
        <View style={{ flexDirection: 'row', flexWrap: 'wrap' }}>
          {['derived_only', 'raw_30d', 'raw_90d', 'raw_1y'].map((policy) => (
            <Chip key={policy} label={policy} selected={defaultPolicy === policy} onPress={() => isAdmin && setDefaultPolicyOverride(policy)} />
          ))}
        </View>
        {isAdmin ? <Button label="Save settings" onPress={() => saveSettings.mutate()} loading={saveSettings.isPending} /> : null}
      </Card>

      <SectionHeader title="Members" subtitle={String(membersQuery.data?.length || 0) + ' staff and patients'} />
      <Card>
        {membersQuery.isPending ? <LoadingBlock /> : null}
        {membersQuery.isError ? <ErrorBlock message={(membersQuery.error as Error).message} onRetry={() => membersQuery.refetch()} /> : null}
        {membersQuery.data?.length === 0 ? (
          <AppText variant="small" color={colors.muted}>
            No members returned.
          </AppText>
        ) : null}
        {membersQuery.data?.map((member: any) => (
          <View key={String(member.membership_id)}>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', paddingVertical: 7 }}>
              <View style={{ flex: 1 }}>
                <AppText variant="bodyStrong">{member.full_name || member.email}</AppText>
                <AppText variant="tiny" color={colors.muted}>
                  {member.email} | {titleCase(String(member.role))} | {member.status}
                </AppText>
              </View>
              {isAdmin && member.user_id !== user?.id ? (
                <Button
                  label="Remove"
                  size="sm"
                  variant="ghost"
                  fullWidth={false}
                  onPress={() => removeMutation.mutate(String(member.user_id))}
                />
              ) : null}
            </View>
            <Divider />
          </View>
        ))}
      </Card>

      {isAdmin ? (
        <>
          <SectionHeader title="Invite a member" />
          <Card>
            <TextField label="Email" value={inviteEmail} onChangeText={setInviteEmail} keyboardType="email-address" autoCapitalize="none" />
            <View style={{ flexDirection: 'row', flexWrap: 'wrap' }}>
              {['clinician', 'hospital_admin', 'receptionist', 'researcher', 'patient'].map((role) => (
                <Chip key={role} label={role} selected={inviteRole === role} onPress={() => setInviteRole(role)} />
              ))}
            </View>
            <Button
              label="Create invitation"
              onPress={() => inviteMutation.mutate()}
              loading={inviteMutation.isPending}
              disabled={!inviteEmail.includes('@')}
            />
          </Card>
        </>
      ) : null}
    </Screen>
  );
}
