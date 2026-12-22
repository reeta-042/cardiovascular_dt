import React, { useState } from 'react';
import { Alert, Platform, View } from 'react-native';
import { File, Paths } from 'expo-file-system';
import * as Sharing from 'expo-sharing';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { API_BASE_URL } from '../../config';
import { getAccessToken } from '../../api/session';
import { acknowledgeDossierPdf, createAppointment, getDossier, listAppointments } from '../../api/patients';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Badge, Button, Card, Divider, EmptyState, ErrorBlock, KeyValue, LoadingBlock, Screen, SectionHeader } from '../../components/ui';
import { BpCategoryBadge } from '../../components/BpCategoryBadge';
import { MarkdownText } from '../../components/MarkdownText';
import { formatDateTime, titleCase } from '../../lib/format';
import type { TriageStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<TriageStackParamList, 'Dossier'>;

export function DossierScreen({ route }: Props) {
  const { patientId } = route.params;
  const queryClient = useQueryClient();
  const query = useQuery({ queryKey: ['dossier', patientId], queryFn: () => getDossier(patientId) });
  const appointmentsQuery = useQuery({
    queryKey: ['appointments', patientId],
    queryFn: () => listAppointments(patientId),
  });
  const [pdfDigest, setPdfDigest] = useState<string | null>(null);
  const [pdfAckAt, setPdfAckAt] = useState<number | null>(null);
  const dossier: any = query.data;

  const rawAppointments = appointmentsQuery.data;
  const appointments = Array.isArray(rawAppointments)
    ? rawAppointments
    : rawAppointments?.appointments || [];

  const pdfMutation = useMutation({
    mutationFn: async () => {
      const token = getAccessToken();
      const response = await fetch(API_BASE_URL + '/patients/' + encodeURIComponent(patientId) + '/cardiologist-dossier/pdf', {
        headers: token ? { Authorization: 'Bearer ' + token } : undefined,
      });
      if (!response.ok) throw new Error('Could not generate dossier PDF (' + response.status + ').');
      const digest = response.headers.get('x-content-sha256') || response.headers.get('X-Content-SHA256');
      if (!digest) throw new Error('Could not verify this PDF. Please try again.');
      const buffer = await response.arrayBuffer();
      setPdfDigest(digest);
      if (Platform.OS === 'web') {
        const blob = new Blob([buffer], { type: 'application/pdf' });
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url;
        link.download = 'cardiosynx_dossier_' + patientId.slice(0, 8) + '.pdf';
        link.click();
        URL.revokeObjectURL(url);
        return digest;
      }
      const file = new File(Paths.cache, 'cardiosynx_dossier_' + patientId.slice(0, 8) + '.pdf');
      file.create({ overwrite: true, intermediates: true });
      await file.write(new Uint8Array(buffer));
      if (await Sharing.isAvailableAsync()) {
        await Sharing.shareAsync(file.uri, {
          mimeType: 'application/pdf',
          UTI: 'com.adobe.pdf',
          dialogTitle: 'Cardiologist Dossier PDF',
        });
      }
      return digest;
    },
    onSuccess: () => {
      Alert.alert('PDF ready', 'Review the consult summary, then tap Acknowledge PDF to record receipt.');
    },
    onError: (err) => Alert.alert('PDF error', err instanceof Error ? err.message : 'Try again.'),
  });

  const ackMutation = useMutation({
    mutationFn: async () => {
      const digest = pdfDigest || (await pdfMutation.mutateAsync());
      return acknowledgeDossierPdf(patientId, digest);
    },
    onSuccess: (res) => {
      setPdfAckAt(res.timestamp);
      Alert.alert('Receipt acknowledged', 'Recorded receipt for this consult PDF.');
    },
    onError: (err) => Alert.alert('Could not acknowledge', err instanceof Error ? err.message : 'Try again.'),
  });

  const bookMutation = useMutation({
    mutationFn: () =>
      createAppointment(patientId, {
        follow_up_in_days: 7,
        auto_queue_reminder: false,
        reason: '7-day blood pressure follow-up',
      }),
    onSuccess: async () => {
      await queryClient.invalidateQueries({ queryKey: ['appointments', patientId] });
      Alert.alert('Follow-up booked', 'A 7-day return visit was saved.');
    },
    onError: (err) => Alert.alert('Booking failed', err instanceof Error ? err.message : 'Try again.'),
  });

  const notFound = query.error instanceof Error && (query.error as any).status === 404;

  return (
    <Screen refreshing={query.isFetching} onRefresh={() => query.refetch()}>
      {query.isPending ? <LoadingBlock label="Assembling cardiology summary..." /> : null}
      {query.isError && !notFound ? <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} /> : null}
      {notFound ? (
        <EmptyState title="No report yet" message="Run a prediction for this patient before generating the cardiologist dossier." />
      ) : null}

      {dossier ? (
        <>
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
                  Cardiology summary
                </AppText>
                <AppText
                  style={{
                    fontFamily: fonts.serif,
                    fontSize: 31,
                    lineHeight: 34,
                    letterSpacing: -0.5,
                    color: colors.cream,
                  }}
                >
                  Cardiologist{'\n'}dossier
                </AppText>
              </View>
              <BpCategoryBadge category={dossier.hemodynamics?.bp_category} onDark />
            </View>
            <View style={{ flexDirection: 'row', marginTop: spacing.lg, paddingTop: spacing.md, borderTopWidth: 1, borderTopColor: colors.panelLine }}>
              <View style={{ flex: 1 }}>
                <AppText variant="micro" color="rgba(244,239,230,0.38)">
                  Version
                </AppText>
                <AppText variant="small" color={colors.creamSoft} style={{ marginTop: 2 }}>
                  {dossier.dossier_version}
                </AppText>
              </View>
              <View style={{ flex: 1.4 }}>
                <AppText variant="micro" color="rgba(244,239,230,0.38)">
                  Generated
                </AppText>
                <AppText variant="small" color={colors.creamSoft} style={{ marginTop: 2 }}>
                  {formatDateTime(dossier.generated_at)}
                </AppText>
              </View>
            </View>
            <AppText variant="micro" color="rgba(244,239,230,0.35)" style={{ marginTop: spacing.sm }}>
              Patient {dossier.patient_id} · assigned {dossier.assigned_doctor?.doctor_name || 'unassigned'}
            </AppText>
          </View>

          <SectionHeader kicker="Circulation" title="Circulation values" subtitle="Model-estimated values" />
          <Card>
            <View style={{ flexDirection: 'row', flexWrap: 'wrap' }}>
              <DossierStat label="SBP" value={dossier.hemodynamics?.pressures?.SBP} unit="mmHg" />
              <DossierStat label="DBP" value={dossier.hemodynamics?.pressures?.DBP} unit="mmHg" />
              <DossierStat label="MAP" value={dossier.hemodynamics?.pressures?.MAP} unit="mmHg" />
              <DossierStat label="PP" value={dossier.hemodynamics?.pressures?.PP} unit="mmHg" />
              <DossierStat label="R" value={dossier.hemodynamics?.R_systemic_resistance} unit="mmHg*s/mL" warn />
              <DossierStat label="C" value={dossier.hemodynamics?.C_arterial_compliance} unit="mL/mmHg" warn />
              <DossierStat label="SV" value={dossier.hemodynamics?.stroke_volume_ml} unit="mL" warn />
              <DossierStat label="HR" value={dossier.hemodynamics?.heart_rate_bpm} unit="bpm" />
              <DossierStat label="CO" value={dossier.hemodynamics?.cardiac_output_l_per_min} unit="L/min" />
              <DossierStat label="TPRI" value={dossier.hemodynamics?.estimated_tpri} unit="dynes*s*cm^-5" warn />
            </View>
            <AppText variant="tiny" color={colors.warn} style={{ marginTop: spacing.sm }}>
              R, C, SV and derived TPRI are unvalidated research estimates.
            </AppText>
          </Card>

          <SectionHeader kicker="Vascular" title="Aging & compliance" />
          <Card tone={dossier.vascular_compliance?.stiffening_alert ? 'danger' : 'default'}>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <AppText variant="h3">{dossier.vascular_compliance?.category || 'Compliance assessment'}</AppText>
              {dossier.vascular_compliance?.stiffening_alert ? <Badge label="Stiffening alert" tone="danger" dot /> : <Badge label="Reference range ok" tone="success" />}
            </View>
            <KeyValue label="C value" value={String(dossier.vascular_compliance?.c_value_ml_per_mmhg ?? '--') + ' mL/mmHg'} />
            <KeyValue label="Reference" value={String(dossier.vascular_compliance?.reference_range || '1.2 - 2.0 mL/mmHg')} />
            <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 6, lineHeight: 19 }}>
              {dossier.vascular_compliance?.clinical_implication}
            </AppText>
          </Card>

          <SectionHeader kicker="Rhythm" title="24h diurnal BP" />
          <Card>
            <KeyValue label="Pattern" value={String(dossier.diurnal_dynamics?.circadian_pattern || '--')} />
            <KeyValue label="Daytime MAP" value={formatOptional(dossier.diurnal_dynamics?.daytime_mean_map_mmhg) + ' mmHg'} />
            <KeyValue label="Nighttime MAP" value={formatOptional(dossier.diurnal_dynamics?.nighttime_mean_map_mmhg) + ' mmHg'} />
            <KeyValue label="Dipping ratio" value={formatOptional(dossier.diurnal_dynamics?.dipping_ratio_percent) + ' %'} />
            <AppText variant="small" color={colors.muted} style={{ marginTop: 6, lineHeight: 19 }}>
              {dossier.diurnal_dynamics?.clinical_significance}
            </AppText>
          </Card>

          <SectionHeader kicker="Waveform" title="PTT dynamics" />
          <Card>
            <KeyValue label="Mean PTT" value={formatOptional(dossier.ptt_dynamics?.mean_ptt_ms) + ' ms'} />
            <KeyValue label="Variability" value={formatOptional(dossier.ptt_dynamics?.ptt_variability_ms) + ' ms'} />
            <KeyValue label="Samples" value={String(dossier.ptt_dynamics?.samples_analyzed ?? 0)} />
            <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 6, lineHeight: 19 }}>
              {dossier.ptt_dynamics?.stiffness_indicator}
            </AppText>
          </Card>

          <SectionHeader kicker="Correlates" title="EHR clinical" />
          <Card>
            <AppText variant="h3" style={{ marginBottom: spacing.xs }}>
              Renal
            </AppText>
            <KeyValue label="Creatinine" value={formatOptional(dossier.ehr_correlates?.renal_markers?.creatinine_mg_dl) + ' mg/dL'} />
            <KeyValue label="eGFR (CKD-EPI 2021)" value={formatOptional(dossier.ehr_correlates?.renal_markers?.egfr_ckd_epi_2021) + ' mL/min/1.73m2'} />
            <KeyValue label="CKD stage" value={String(dossier.ehr_correlates?.renal_markers?.ckd_stage || '--')} />
            <Divider style={{ marginVertical: spacing.sm }} />
            <AppText variant="h3" style={{ marginBottom: spacing.xs }}>
              Metabolic & lipid
            </AppText>
            <KeyValue label="Total cholesterol" value={formatOptional(dossier.ehr_correlates?.lipid_panel?.total_cholesterol_mg_dl) + ' mg/dL'} />
            <KeyValue label="HDL" value={formatOptional(dossier.ehr_correlates?.lipid_panel?.hdl_mg_dl) + ' mg/dL'} />
            <KeyValue label="ASCVD 10yr risk" value={formatOptional(dossier.ehr_correlates?.lipid_panel?.ascvd_10yr_risk_percent) + ' %'} />
            <AppText variant="tiny" color={colors.warn} style={{ marginTop: spacing.sm }}>
              eGFR and ASCVD are published risk equations - unvalidated in this project.
            </AppText>
          </Card>

          <SectionHeader kicker="Guidelines" title="Decision support" />
          <Card>
            <AppText variant="tiny" color={colors.muted}>
              {dossier.clinical_decision_support?.source}
            </AppText>
            <KeyValue label="BP goal" value={String(dossier.clinical_decision_support?.bp_goal || '--')} />
            <ListBlock title="Diagnostic" items={dossier.clinical_decision_support?.diagnostic_considerations} />
            <ListBlock title="Pharmacological" items={dossier.clinical_decision_support?.pharmacological_considerations} />
            <AppText variant="tiny" color={colors.muted} style={{ marginTop: 6, lineHeight: 17 }}>
              {dossier.clinical_decision_support?.disclaimer}
            </AppText>
          </Card>

          <SectionHeader kicker="Narrative" title="Specialist consult" subtitle={String(dossier.specialist_consult_narrative?.verification || '')} />
          <Card tone="flat">
            <MarkdownText
              text={dossier.specialist_consult_narrative?.text}
              variant="small"
              color={colors.inkSoft}
              style={{ lineHeight: 19 }}
            />
            <AppText variant="tiny" color={colors.muted} style={{ marginTop: 6 }}>
              Source: {String(dossier.specialist_consult_narrative?.source || 'deterministic_rules').includes('deterministic') ? 'Guideline rules' : titleCase(String(dossier.specialist_consult_narrative?.source))}
            </AppText>
          </Card>

          <SectionHeader kicker="Handover" title="PDF & follow-up" subtitle="Export receipt and 7-day return visit" />
          <Card>
            <View style={{ flexDirection: 'row', gap: spacing.sm }}>
              <Button
                label={pdfDigest ? 'PDF ready' : 'Render PDF'}
                variant="secondary"
                size="sm"
                fullWidth={false}
                style={{ flex: 1 }}
                loading={pdfMutation.isPending}
                onPress={() => pdfMutation.mutate()}
              />
              <Button
                label={pdfAckAt ? 'Acknowledged' : 'Acknowledge PDF'}
                variant="primary"
                size="sm"
                fullWidth={false}
                style={{ flex: 1 }}
                loading={ackMutation.isPending}
                onPress={() => ackMutation.mutate()}
              />
            </View>
            {pdfDigest ? (
              <AppText variant="micro" color={colors.muted} style={{ marginTop: spacing.sm }}>
                Document ref {pdfDigest.slice(0, 12)}{pdfAckAt ? ' · Receipt recorded ' + formatDateTime(pdfAckAt) : ''}
              </AppText>
            ) : null}

            <Divider />

            <Button
              label="Book 7-day follow-up"
              variant="secondary"
              size="sm"
              loading={bookMutation.isPending}
              onPress={() => bookMutation.mutate()}
            />
            {appointments.length > 0 ? (
              <View style={{ marginTop: spacing.md, gap: 6 }}>
                {appointments.slice(0, 3).map((appt) => (
                  <KeyValue
                    key={appt.appointment_id}
                    label={appt.reason || 'Follow-up'}
                    value={titleCase(appt.status) + (appt.scheduled_for ? ' · ' + formatDateTime(appt.scheduled_for) : '')}
                  />
                ))}
              </View>
            ) : (
              <AppText variant="micro" color={colors.muted} style={{ marginTop: spacing.sm }}>
                No follow-up visits booked yet.
              </AppText>
            )}
          </Card>
        </>
      ) : null}
    </Screen>
  );
}

function formatOptional(value: unknown): string {
  if (value === null || value === undefined) return '--';
  const number = Number(value);
  return Number.isNaN(number) ? String(value) : String(Math.round(number * 10) / 10);
}

function DossierStat({ label, value, unit, warn }: { label: string; value?: number; unit: string; warn?: boolean }) {
  return (
    <View style={{ width: '33.33%', paddingVertical: 9 }}>
      <AppText variant="micro" color={colors.muted}>
        {label}
      </AppText>
      <AppText
        style={{
          fontFamily: fonts.semibold,
          fontSize: 20,
          letterSpacing: -0.6,
          color: warn ? colors.warn : colors.ink,
          fontVariant: ['tabular-nums'],
          marginTop: 2,
        }}
      >
        {value !== undefined && value !== null ? String(Math.round(Number(value) * 10) / 10) : '--'}
      </AppText>
      <AppText variant="micro" color={colors.mutedLight}>
        {unit}
      </AppText>
    </View>
  );
}

function ListBlock({ title, items }: { title: string; items?: string[] }) {
  if (!items || items.length === 0) return null;
  return (
    <View style={{ marginTop: spacing.sm }}>
      <AppText variant="bodyStrong" style={{ marginBottom: 4 }}>
        {title}
      </AppText>
      {items.map((item, index) => (
        <AppText key={String(index)} variant="small" color={colors.inkSoft} style={{ marginBottom: 3, lineHeight: 18 }}>
          {'\u2022 ' + item}
        </AppText>
      ))}
    </View>
  );
}
