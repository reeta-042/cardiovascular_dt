import React from 'react';
import { Alert, Pressable, View } from 'react-native';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import { getAnalysis, getPatient, assignDoctor } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Badge, Button, Card, Divider, EmptyState, ErrorBlock, KeyValue, LoadingBlock, Screen, SectionHeader } from '../../components/ui';
import { BpCategoryBadge } from '../../components/BpCategoryBadge';
import { RedFlagBanner } from '../../components/RedFlagBanner';
import { ValidationBadge } from '../../components/ValidationBadge';
import { MarkdownText } from '../../components/MarkdownText';
import { VitalsHero } from '../../components/VitalsHero';
import { formatDateTime, titleCase } from '../../lib/format';
import type { TriageStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<TriageStackParamList, 'PatientDetail'>;

export function PatientDetailScreen({ navigation, route }: Props) {
  const { patientId, patientName } = route.params;
  const user = useAuthStore((s) => s.user);
  const queryClient = useQueryClient();

  const patientQuery = useQuery({ queryKey: ['patient', patientId], queryFn: () => getPatient(patientId) });
  const analysisQuery = useQuery({
    queryKey: ['analysis', patientId],
    queryFn: () => getAnalysis(patientId),
    retry: (count, error: any) => (error && error.status === 404 ? false : count < 2),
  });

  const assignMutation = useMutation({
    mutationFn: () => assignDoctor(patientId, user ? user.id : null),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['patient', patientId] });
      Alert.alert('Assigned', 'This patient is now assigned to you.');
    },
    onError: (err) => Alert.alert('Could not assign', err instanceof Error ? err.message : 'Try again.'),
  });

  const report = analysisQuery.data?.report || null;
  const prognosis = analysisQuery.data?.prognosis;
  const patient = patientQuery.data;
  const notFound = analysisQuery.error instanceof Error && (analysisQuery.error as any).status === 404;

  const number = (group: 'pressure' | 'theta', key: string): number | null => {
    const raw = report?.[group]?.[key]?.value;
    if (raw === undefined || raw === null) return null;
    const value = Number(raw);
    return Number.isNaN(value) ? null : value;
  };

  const pct = typeof prognosis?.progression_probability === 'number' ? Number(prognosis.progression_probability) * 100 : null;

  return (
    <Screen refreshing={analysisQuery.isFetching} onRefresh={() => { void analysisQuery.refetch(); void patientQuery.refetch(); }}>
      <View
        style={{
          backgroundColor: colors.panel,
          borderRadius: radius.xxl,
          borderWidth: 1,
          borderColor: colors.panelLine,
          padding: spacing.xl,
          marginBottom: spacing.md,
        }}
      >
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'flex-start' }}>
          <View style={{ flex: 1, paddingRight: spacing.sm }}>
            <AppText variant="kicker" color="rgba(244,239,230,0.42)" style={{ marginBottom: 8 }}>
              Patient record
            </AppText>
            <AppText
              style={{
                fontFamily: fonts.serif,
                fontSize: 31,
                lineHeight: 34,
                letterSpacing: -0.5,
                color: colors.cream,
              }}
              numberOfLines={2}
            >
              {patient?.full_name || patientName || patientId.slice(0, 8)}
            </AppText>
            <AppText variant="micro" color="rgba(244,239,230,0.4)" style={{ marginTop: 6 }}>
              {patientId}
            </AppText>
          </View>
          {report ? <BpCategoryBadge category={report.patient_summary?.bp_category} onDark /> : null}
        </View>

        <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm }}>
          <DarkChip label={patient ? titleCase(patient.consent_status) + ' consent' : 'consent unknown'} />
          <DarkChip label={patient?.retention_policy || 'retention unknown'} muted />
        </View>

        <View style={{ flexDirection: 'row', alignItems: 'center', marginTop: spacing.lg, paddingTop: spacing.md, borderTopWidth: 1, borderTopColor: colors.panelLine }}>
          <View style={{ flex: 1 }}>
            <AppText variant="micro" color="rgba(244,239,230,0.4)">
              Assigned doctor
            </AppText>
            <AppText variant="small" color={colors.creamSoft} style={{ marginTop: 2 }} numberOfLines={1}>
              {patient?.assigned_doctor_id || 'Unassigned'}
            </AppText>
          </View>
          {!patient?.assigned_doctor_id || patient.assigned_doctor_id !== user?.id ? (
            <Button
              label="Assign to me"
              variant="light"
              size="sm"
              fullWidth={false}
              onPress={() => assignMutation.mutate()}
              loading={assignMutation.isPending}
            />
          ) : (
            <Badge label="Yours" tone="success" dot />
          )}
        </View>
      </View>

      {analysisQuery.isPending ? <LoadingBlock label="Loading clinical report" /> : null}
      {analysisQuery.isError && !notFound ? <ErrorBlock message={(analysisQuery.error as Error).message} onRetry={() => analysisQuery.refetch()} /> : null}

      {notFound || (!report && !analysisQuery.isPending) ? (
        <EmptyState
          title="No report yet"
          message="This patient needs a starting clinic record and a prediction before circulation estimates are available."
          action={
            <Button
              label="Add EHR reading"
              onPress={() =>
                navigation.getParent<any>()?.navigate('PatientsTab', {
                  screen: 'EhrIntakeForPatient',
                  initial: false,
                  params: { patientId, patientName },
                })
              }
            />
          }
        />
      ) : null}

      <SectionHeader kicker="Workspace" title="Clinical actions" />
      <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm, marginBottom: spacing.md }}>
        <ActionButton
          icon="git-compare-outline"
          label="Run what-if"
          caption={report ? 'Simulate & promote' : 'Needs baseline report'}
          onPress={() => {
            if (!report) {
              Alert.alert('Baseline report needed', 'Add an EHR reading or record a wearable scan before running a what-if simulation.');
              return;
            }
            navigation.navigate('ClinicianWhatIf', { patientId, patientName });
          }}
        />
        <ActionButton
          icon="add-circle-outline"
          label="Add EHR reading"
          caption="Cuff BP & labs"
          onPress={() =>
            navigation.getParent<any>()?.navigate('PatientsTab', {
              screen: 'EhrIntakeForPatient',
              initial: false,
              params: { patientId, patientName },
            })
          }
        />
        <ActionButton icon="pulse-outline" label="Live monitor" caption="Live waveform sharing" onPress={() => navigation.navigate('LiveTelemetry', { patientId, patientName })} />
        <ActionButton icon="document-text-outline" label="Cardiologist dossier" caption="Report, PDF & follow-up" onPress={() => navigation.navigate('Dossier', { patientId, patientName })} />
        <ActionButton icon="shield-checkmark-outline" label="Audit log" caption="Access trail" onPress={() => navigation.navigate('PatientAudit', { patientId, patientName })} />
      </View>

      {report ? (
        <>
          <RedFlagBanner flags={report.patient_summary?.red_flags} />

          <VitalsHero
            sbp={number('pressure', 'SBP')}
            dbp={number('pressure', 'DBP')}
            map={number('pressure', 'MAP')}
            pp={number('pressure', 'PP')}
            hr={number('theta', 'HR')}
            category={report.patient_summary?.bp_category}
            updatedAt={formatDateTime(report.generated_from_timestamp)}
            flagCount={report.patient_summary?.red_flags?.length || 0}
          />

          <SectionHeader kicker="Circulation" title="Circulation values" subtitle="Model-estimated values" />
          <Card>
            <MarkdownText
              text={report.clinician_summary?.text}
              variant="body"
              color={colors.inkSoft}
              style={{ lineHeight: 22 }}
            />
            <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm, marginTop: spacing.md }}>
              <Badge label={titleCase(String(report.clinician_summary?.hemodynamic_assessment?.vascular_resistance_category || 'resistance n/a'))} tone="primary" />
              <Badge label={titleCase(String(report.clinician_summary?.hemodynamic_assessment?.arterial_compliance_category || 'compliance n/a'))} tone="accent" />
            </View>
            <AppText variant="micro" color={colors.muted} style={{ marginTop: spacing.sm }}>
              Typical model error ±{String(report.clinician_summary?.hemodynamic_assessment?.model_error_rmse_mmhg || '10.6')} mmHg.
            </AppText>
          </Card>

          <Card>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: spacing.sm }}>
              <AppText variant="h3">Circulation model</AppText>
              <ValidationBadge compact />
            </View>
            {['R', 'C', 'SV'].map((key) => (
              <View key={key}>
                <KeyValue
                  label={key + ' (' + String(report.theta?.[key]?.unit || '') + ')'}
                  value={
                    String(report.theta?.[key]?.value !== undefined ? Number(report.theta[key].value).toFixed(2) : '--') +
                    '  [' +
                    String(report.theta?.[key]?.lo !== undefined ? Number(report.theta[key].lo).toFixed(2) : '?') +
                    ', ' +
                    String(report.theta?.[key]?.hi !== undefined ? Number(report.theta[key].hi).toFixed(2) : '?') +
                    ']'
                  }
                  tone={colors.warn}
                />
                <Divider />
              </View>
            ))}
            <KeyValue label="HR (bpm)" value={String(report.theta?.HR?.value !== undefined ? Math.round(Number(report.theta.HR.value)) : '--')} />
            <Divider />
            <KeyValue label="PP (mmHg)" value={String(report.pressure?.PP?.value !== undefined ? Math.round(Number(report.pressure.PP.value)) : '--')} />
            <View style={{ flexDirection: 'row', alignItems: 'flex-start', marginTop: spacing.sm }}>
              <View style={{ width: 4, height: 4, borderRadius: 2, backgroundColor: colors.warn, marginTop: 6, marginRight: 8 }} />
              <AppText variant="micro" color={colors.warn} style={{ flex: 1, lineHeight: 15 }}>
                R, C and SV are unvalidated research estimates. Read them as directional only.
              </AppText>
            </View>
          </Card>

          <SectionHeader kicker="Longitudinal" title="Prognosis" />
          <Card>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'baseline' }}>
              <AppText variant="kicker" color={colors.muted}>
                Status
              </AppText>
              <AppText variant="bodyStrong">{titleCase(String(prognosis?.status || 'not_ready'))}</AppText>
            </View>
            {pct !== null ? (
              <>
                <View style={{ flexDirection: 'row', alignItems: 'flex-end', marginTop: spacing.md }}>
                  <AppText style={{ fontFamily: fonts.semibold, fontSize: 44, letterSpacing: -1.8, color: colors.warn, fontVariant: ['tabular-nums'] }}>
                    {pct.toFixed(1)}
                  </AppText>
                  <AppText variant="small" color={colors.muted} style={{ marginBottom: 8, marginLeft: 4 }}>
                    % progression probability
                  </AppText>
                </View>
                <View style={{ height: 3, borderRadius: 2, backgroundColor: colors.surfaceSunken, marginTop: spacing.sm, marginBottom: spacing.md, overflow: 'hidden' }}>
                  <View style={{ width: Math.min(100, Math.max(2, pct)) + '%', height: 3, backgroundColor: colors.warn }} />
                </View>
              </>
            ) : null}
            <KeyValue label="Visits used" value={String(prognosis?.visits_used ?? '--')} />
            <AppText variant="micro" color={colors.muted} style={{ marginTop: 8, lineHeight: 16 }}>
              {prognosis?.history_caveat || prognosis?.reason || 'No progression estimate available.'}
            </AppText>
          </Card>

          <AppText variant="micro" color={colors.mutedLight} style={{ marginTop: spacing.md }}>
            Report generated {formatDateTime(report.generated_from_timestamp)} · model {report.model_version}.
          </AppText>
        </>
      ) : null}
    </Screen>
  );
}

function DarkChip({ label, muted }: { label: string; muted?: boolean }) {
  return (
    <View
      style={{
        borderRadius: radius.pill,
        borderWidth: 1,
        borderColor: muted ? 'rgba(244,239,230,0.14)' : 'rgba(244,239,230,0.26)',
        backgroundColor: muted ? 'transparent' : 'rgba(244,239,230,0.06)',
        paddingHorizontal: 10,
        paddingVertical: 4,
      }}
    >
      <AppText variant="micro" color={muted ? 'rgba(244,239,230,0.46)' : 'rgba(244,239,230,0.8)'}>
        {label}
      </AppText>
    </View>
  );
}

function ActionButton({
  icon,
  label,
  caption,
  onPress,
}: {
  icon: keyof typeof Ionicons.glyphMap;
  label: string;
  caption: string;
  onPress: () => void;
}) {
  return (
    <Pressable
      onPress={onPress}
      style={({ pressed }) => ({
        flexBasis: '48%',
        flexGrow: 1,
        backgroundColor: colors.surface,
        borderWidth: 1,
        borderColor: colors.line,
        borderRadius: radius.lg,
        padding: 14,
        opacity: pressed ? 0.7 : 1,
      })}
    >
      <Ionicons name={icon} size={17} color={colors.inkSoft} style={{ marginBottom: 12 }} />
      <AppText variant="bodyStrong" style={{ fontSize: 14 }}>
        {label}
      </AppText>
      <AppText variant="micro" color={colors.muted} style={{ marginTop: 3 }}>
        {caption}
      </AppText>
    </Pressable>
  );
}
