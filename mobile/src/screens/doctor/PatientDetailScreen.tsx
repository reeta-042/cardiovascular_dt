import React from 'react';
import { Alert, Pressable, View } from 'react-native';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { getAnalysis, getPatient, assignDoctor } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import { AppText, Badge, Button, Card, Divider, EmptyState, ErrorBlock, KeyValue, LoadingBlock, Screen, SectionHeader } from '../../components/ui';
import { BpCategoryBadge } from '../../components/BpCategoryBadge';
import { MetricTile } from '../../components/MetricTile';
import { RedFlagBanner } from '../../components/RedFlagBanner';
import { ValidationBadge } from '../../components/ValidationBadge';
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

  return (
    <Screen refreshing={analysisQuery.isFetching} onRefresh={() => { void analysisQuery.refetch(); void patientQuery.refetch(); }}>
      <Card>
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'flex-start' }}>
          <View style={{ flex: 1, paddingRight: spacing.sm }}>
            <AppText variant="h2">{patient?.full_name || patientName || patientId.slice(0, 8)}</AppText>
            <AppText variant="tiny" color={colors.muted} style={{ marginTop: 3 }}>
              {patientId}
            </AppText>
          </View>
          {report ? <BpCategoryBadge category={report.patient_summary?.bp_category} large /> : null}
        </View>
        <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.md }}>
          <Badge label={patient ? titleCase(patient.consent_status) + ' consent' : 'consent unknown'} tone={patient?.consent_status === 'granted' ? 'success' : 'warn'} />
          <Badge label={patient?.retention_policy || 'retention unknown'} tone="default" />
        </View>
        <AppText variant="tiny" color={colors.muted} style={{ marginTop: spacing.sm }}>
          Assigned doctor: {patient?.assigned_doctor_id || 'unassigned'}
        </AppText>
        {(!patient?.assigned_doctor_id || patient.assigned_doctor_id !== user?.id) ? (
          <Button
            label="Assign to me"
            variant="secondary"
            size="sm"
            onPress={() => assignMutation.mutate()}
            loading={assignMutation.isPending}
            style={{ marginTop: spacing.md }}
          />
        ) : null}
      </Card>

      {analysisQuery.isPending ? <LoadingBlock label="Loading clinical report..." /> : null}
      {analysisQuery.isError && !notFound ? <ErrorBlock message={(analysisQuery.error as Error).message} onRetry={() => analysisQuery.refetch()} /> : null}

      {notFound || (!report && !analysisQuery.isPending) ? (
        <EmptyState
          title="No twin report yet"
          message="This patient needs an initial EHR prior and a prediction before Tier 2 hemodynamics are available."
          action={
            <Button
              label="Add EHR reading"
              onPress={() =>
                navigation.getParent<any>()?.navigate('PatientsTab', {
                  screen: 'EhrIntakeForPatient',
                  params: { patientId, patientName },
                })
              }
            />
          }
        />
      ) : null}

      {report ? (
        <>
          <RedFlagBanner flags={report.patient_summary?.red_flags} />

          <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm, marginBottom: spacing.md }}>
            <MetricTile label="SBP" value={String(Math.round(Number(report.pressure?.SBP?.value || 0)))} unit="mmHg" hint="Validated" validated />
            <MetricTile label="DBP" value={String(Math.round(Number(report.pressure?.DBP?.value || 0)))} unit="mmHg" hint="Validated" validated />
            <MetricTile label="MAP" value={String(Math.round(Number(report.pressure?.MAP?.value || 0)))} unit="mmHg" hint="Validated" validated />
            <MetricTile label="Heart rate" value={String(Math.round(Number(report.theta?.HR?.value || 0)))} unit="bpm" hint="Validated" validated />
          </View>

          <SectionHeader title="Tier 2 hemodynamics" subtitle="Deterministic Windkessel parameters" />
          <Card>
            <AppText variant="body" color={colors.inkSoft} style={{ lineHeight: 21 }}>
              {report.clinician_summary?.text}
            </AppText>
            <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.md }}>
              <Badge label={titleCase(String(report.clinician_summary?.hemodynamic_assessment?.vascular_resistance_category || 'resistance n/a'))} tone="primary" />
              <Badge label={titleCase(String(report.clinician_summary?.hemodynamic_assessment?.arterial_compliance_category || 'compliance n/a'))} tone="violet" />
            </View>
            <AppText variant="tiny" color={colors.muted} style={{ marginTop: spacing.sm }}>
              Model error +/- {String(report.clinician_summary?.hemodynamic_assessment?.model_error_rmse_mmhg || '10.6')} mmHg patient RMSE.
            </AppText>
          </Card>

          <Card>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: spacing.sm }}>
              <AppText variant="h3">Windkessel parameters</AppText>
              <ValidationBadge compact />
            </View>
            {['R', 'C', 'SV'].map((key) => (
              <View key={key}>
                <KeyValue
                  label={key + ' (' + String(report.theta?.[key]?.unit || '') + ')'}
                  value={
                    String(report.theta?.[key]?.value !== undefined ? Number(report.theta[key].value).toFixed(2) : '--') +
                    ' [' +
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
            <AppText variant="tiny" color={colors.warn} style={{ marginTop: spacing.sm }}>
              R, C and SV are unvalidated research estimates. Read them as directional only.
            </AppText>
          </Card>

          <SectionHeader title="Prognosis" />
          <Card tone="flat">
            <KeyValue label="Status" value={titleCase(String(prognosis?.status || 'not_ready'))} />
            {typeof prognosis?.progression_probability === 'number' ? (
              <KeyValue label="Progression probability" value={(Number(prognosis.progression_probability) * 100).toFixed(1) + '%'} tone={colors.warn} />
            ) : null}
            <KeyValue label="Visits used" value={String(prognosis?.visits_used ?? '--')} />
            <AppText variant="tiny" color={colors.muted} style={{ marginTop: 6, lineHeight: 17 }}>
              {prognosis?.history_caveat || prognosis?.reason || 'No progression estimate available.'}
            </AppText>
          </Card>

          <SectionHeader title="Actions" />
          <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm }}>
            <ActionButton label="Live monitor" onPress={() => navigation.navigate('LiveTelemetry', { patientId, patientName })} />
            <ActionButton label="Cardiologist dossier" onPress={() => navigation.navigate('Dossier', { patientId, patientName })} />
            <ActionButton label="Run & promote what-if" onPress={() => navigation.navigate('ClinicianWhatIf', { patientId, patientName })} />
            <ActionButton label="Audit log" onPress={() => navigation.navigate('PatientAudit', { patientId, patientName })} />
          </View>

          <AppText variant="tiny" color={colors.muted} style={{ marginTop: spacing.md }}>
            Report generated {formatDateTime(report.generated_from_timestamp)} | model {report.model_version}.
          </AppText>
        </>
      ) : null}
    </Screen>
  );
}

function ActionButton({ label, onPress }: { label: string; onPress: () => void }) {
  return (
    <Pressable
      onPress={onPress}
      style={{
        width: '48%',
        backgroundColor: colors.surface,
        borderWidth: 1,
        borderColor: colors.line,
        borderRadius: radius.md,
        padding: spacing.md,
      }}
    >
      <AppText variant="bodyStrong" color={colors.primary}>
        {label}
      </AppText>
    </Pressable>
  );
}
