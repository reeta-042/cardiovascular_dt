import React, { useState } from 'react';
import { Alert, Switch, View } from 'react-native';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { getPromotedScenarios, getScenarioChart, promoteScenario, runWhatIf } from '../../api/assistant';
import { getAnalysis } from '../../api/patients';
import { colors, fonts, radius, spacing } from '../../theme';
import { AppText, Button, Card, ErrorBlock, LoadingBlock, Screen, SectionHeader, TextField } from '../../components/ui';
import { HypotheticalBanner } from '../../components/HypotheticalBanner';
import { MarkdownText } from '../../components/MarkdownText';
import { WaveformChart } from '../../components/WaveformChart';
import type { TriageStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<TriageStackParamList, 'ClinicianWhatIf'>;

export function ClinicianWhatIfScreen({ route }: Props) {
  const { patientId, patientName } = route.params;
  const queryClient = useQueryClient();
  const analysis = useQuery({ queryKey: ['analysis', patientId], queryFn: () => getAnalysis(patientId) });
  const promotedQuery = useQuery({
    queryKey: ['promoted-scenarios', patientId],
    queryFn: () => getPromotedScenarios(patientId, 'cardiologist'),
  });
  const baselineReport = analysis.data?.report;
  const [sbpOverride, setSbpOverride] = useState<string | null>(null);
  const [dbpOverride, setDbpOverride] = useState<string | null>(null);
  const [hrOverride, setHrOverride] = useState<string | null>(null);
  const [svOverride, setSvOverride] = useState<string | null>(null);
  const sbp = sbpOverride ?? roundText(baselineReport?.pressure?.SBP?.value);
  const dbp = dbpOverride ?? roundText(baselineReport?.pressure?.DBP?.value);
  const hr = hrOverride ?? roundText(baselineReport?.theta?.HR?.value);
  const sv = svOverride ?? roundText(baselineReport?.theta?.SV?.value);
  const [scenario, setScenario] = useState<any>(null);
  const [chart, setChart] = useState<any>(null);
  const [notes, setNotes] = useState('');
  const [shareCardiologist, setShareCardiologist] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runMutation = useMutation({
    mutationFn: async () => {
      const report = analysis.data?.report;
      if (!report) throw new Error('No baseline report is available for this patient.');
      const changes: { parameter: string; mode: 'set'; value: number }[] = [];
      const addChange = (parameter: string, raw: string, baselineVal: unknown, label: string) => {
        if (raw.trim() === '') return;
        const parsed = Number(raw);
        if (!Number.isFinite(parsed) || parsed <= 0) {
          throw new Error(label + ' must be a valid positive number.');
        }
        if (parsed !== Math.round(Number(baselineVal))) {
          changes.push({ parameter, mode: 'set', value: parsed });
        }
      };
      addChange('sbp', sbp, report.pressure?.SBP?.value, 'SBP');
      addChange('dbp', dbp, report.pressure?.DBP?.value, 'DBP');
      addChange('heart_rate', hr, report.theta?.HR?.value, 'Heart rate');
      addChange('stroke_volume_ml', sv, report.theta?.SV?.value, 'Stroke volume');
      if (changes.length === 0) throw new Error('Change at least one parameter before running the scenario.');
      const result = await runWhatIf(patientId, changes);
      const chartResult = await getScenarioChart(patientId, result.chart_id);
      return { result, chartResult };
    },
    onSuccess: ({ result, chartResult }) => {
      setScenario(result);
      setChart(chartResult);
      setError(null);
    },
    onError: (err) => setError(err instanceof Error ? err.message : 'Simulation failed.'),
  });

  const promoteMutation = useMutation({
    mutationFn: () =>
      promoteScenario(patientId, scenario.scenario_id, {
        share_with_patient: false,
        share_with_cardiologist: shareCardiologist,
        clinician_notes: notes.trim() || undefined,
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['promoted-scenarios', patientId] });
      Alert.alert('Scenario promoted', 'Visibility was updated for this scenario.');
      setScenario((prev: any) => prev ? { ...prev, clinician_notes: notes, promoted_to_patient: false, promoted_to_cardiologist: shareCardiologist } : prev);
    },
    onError: (err) => Alert.alert('Could not promote', err instanceof Error ? err.message : 'Try again.'),
  });

  const baseline = scenario?.baseline?.pressures || {};
  const simulated = scenario?.scenario?.pressures || {};

  return (
    <Screen>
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
        <AppText variant="kicker" color="rgba(244,239,230,0.42)" style={{ marginBottom: 8 }}>
          Clinician simulation
        </AppText>
        <AppText
          style={{
            fontFamily: fonts.serif,
            fontSize: 29,
            lineHeight: 32,
            letterSpacing: -0.4,
            color: colors.cream,
          }}
          numberOfLines={2}
        >
          {patientName || 'Patient'}
        </AppText>
        <AppText variant="micro" color="rgba(244,239,230,0.4)" style={{ marginTop: 5 }}>
          {patientId}
        </AppText>
      </View>

      <HypotheticalBanner text="Clinician simulation. These results stay in the clinician workspace and are never shown in the patient app." />

      <SectionHeader kicker="Inputs" title="Parameters" subtitle="Prefilled from the current report" />
      <Card>
        {analysis.isPending ? <LoadingBlock /> : null}
        {analysis.isError ? <ErrorBlock message={(analysis.error as Error).message} onRetry={() => analysis.refetch()} /> : null}
        <View style={{ flexDirection: 'row', gap: spacing.sm }}>
          <TextField label="SBP (mmHg)" value={sbp} onChangeText={setSbpOverride} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
          <TextField label="DBP (mmHg)" value={dbp} onChangeText={setDbpOverride} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
        </View>
        <View style={{ flexDirection: 'row', gap: spacing.sm }}>
          <TextField label="Heart rate (bpm)" value={hr} onChangeText={setHrOverride} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
          <TextField label="Stroke volume (mL)" value={sv} onChangeText={setSvOverride} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
        </View>
        {error ? (
          <AppText variant="small" color={colors.danger} style={{ marginBottom: spacing.sm }}>
            {error}
          </AppText>
        ) : null}
        <View style={{ flexDirection: 'row', gap: spacing.sm, marginBottom: spacing.sm }}>
          <Button
            label="+5 bpm HR"
            variant="secondary"
            size="sm"
            fullWidth={false}
            style={{ flex: 1 }}
            onPress={() => {
              const current = Number(hr) || Math.round(Number(baselineReport?.theta?.HR?.value) || 70);
              setHrOverride(String(current + 5));
            }}
          />
          <Button
            label="Reset baseline"
            variant="ghost"
            size="sm"
            fullWidth={false}
            style={{ flex: 1 }}
            onPress={() => {
              setSbpOverride(null);
              setDbpOverride(null);
              setHrOverride(null);
              setSvOverride(null);
              setScenario(null);
              setChart(null);
              setError(null);
            }}
          />
        </View>
        <Button label="Run simulation" onPress={() => runMutation.mutate()} loading={runMutation.isPending} />
      </Card>

      {scenario ? (
        <>
          <SectionHeader kicker="Output" title="Result" subtitle="Baseline → scenario" />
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
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: spacing.sm }}>
              <AppText variant="kicker" color="rgba(244,239,230,0.45)">
                Pressure · mmHg
              </AppText>
              <AppText variant="micro" color="rgba(244,239,230,0.4)">
                baseline → scenario
              </AppText>
            </View>
            {['SBP', 'DBP', 'MAP', 'PP'].map((key, index) => (
              <View
                key={key}
                style={{
                  flexDirection: 'row',
                  alignItems: 'baseline',
                  paddingVertical: 10,
                  borderTopWidth: index === 0 ? 0 : 1,
                  borderTopColor: colors.panelLine,
                }}
              >
                <AppText variant="small" color="rgba(244,239,230,0.5)" style={{ width: 48 }}>
                  {key}
                </AppText>
                <AppText style={{ fontFamily: fonts.semibold, fontSize: 20, color: 'rgba(244,239,230,0.55)', fontVariant: ['tabular-nums'], width: 70 }}>
                  {baseline[key] !== undefined ? Number(baseline[key]).toFixed(1) : '--'}
                </AppText>
                <AppText variant="small" color="rgba(244,239,230,0.3)" style={{ marginHorizontal: 8 }}>
                  →
                </AppText>
                <AppText style={{ fontFamily: fonts.semibold, fontSize: 22, letterSpacing: -0.6, color: '#FF8B97', fontVariant: ['tabular-nums'] }}>
                  {simulated[key] !== undefined ? Number(simulated[key]).toFixed(1) : '--'}
                </AppText>
              </View>
            ))}
            <MarkdownText
              text={scenario.explanation}
              variant="small"
              color="rgba(244,239,230,0.58)"
              style={{ marginTop: spacing.md, lineHeight: 20 }}
            />
          </View>

          {chart && chart.series?.length > 0 ? (
            <Card>
              <View style={{ flexDirection: 'row', alignItems: 'center', gap: spacing.lg, marginBottom: spacing.sm }}>
                {chart.series.map((item: any) => (
                  <View key={item.name} style={{ flexDirection: 'row', alignItems: 'center' }}>
                    <View
                      style={{
                        width: 14,
                        height: 3,
                        borderRadius: 2,
                        backgroundColor: item.name === 'scenario' ? colors.accent : colors.primary,
                        marginRight: 6,
                      }}
                    />
                    <AppText variant="tiny" color={colors.inkSoft}>
                      {item.name === 'scenario' ? 'Scenario' : 'Baseline'}
                    </AppText>
                  </View>
                ))}
              </View>
              <WaveformChart
                series={chart.series.map((item: any) => ({
                  name: item.name,
                  x: item.x,
                  y: item.y,
                  color: item.name === 'scenario' ? colors.accent : colors.primary,
                }))}
                height={180}
              />
            </Card>
          ) : null}

          <SectionHeader kicker="Share" title="Promote scenario" subtitle="Add to the cardiologist dossier" />
          <Card>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <View style={{ flex: 1, paddingRight: spacing.sm }}>
                <AppText variant="body">Share with cardiologist</AppText>
                <AppText variant="micro" color={colors.muted} style={{ marginTop: 2, lineHeight: 15 }}>
                  Simulations are clinician-only and are not shown in the patient app.
                </AppText>
              </View>
              <Switch value={shareCardiologist} onValueChange={setShareCardiologist} trackColor={{ true: colors.primary }} />
            </View>
            <TextField
              label="Clinician notes"
              value={notes}
              onChangeText={setNotes}
              multiline
              placeholder="Context for the care team (max 1000 chars)"
              containerStyle={{ marginTop: spacing.md }}
            />
            <Button
              label="Promote scenario"
              onPress={() => promoteMutation.mutate()}
              disabled={!shareCardiologist}
              loading={promoteMutation.isPending}
            />
          </Card>
        </>
      ) : null}

      {promotedQuery.data && promotedQuery.data.length > 0 ? (
        <>
          <SectionHeader kicker="Saved" title="Promoted scenarios" subtitle="Shared with the cardiologist" />
          {promotedQuery.data.slice(0, 5).map((item) => {
            const pressures = (item.scenario as { pressures?: { SBP?: number; DBP?: number } } | undefined)?.pressures;
            return (
            <Card key={item.scenario_id} tone="flat">
              <AppText variant="bodyStrong">
                SBP {pressures?.SBP !== undefined ? Math.round(Number(pressures.SBP)) : '--'} / DBP {pressures?.DBP !== undefined ? Math.round(Number(pressures.DBP)) : '--'} mmHg
              </AppText>
              {item.clinician_notes ? (
                <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 4 }}>
                  {item.clinician_notes}
                </AppText>
              ) : null}
            </Card>
            );
          })}
        </>
      ) : null}
    </Screen>
  );
}

function roundText(value: unknown): string {
  if (value === undefined || value === null) return '';
  const number = Number(value);
  return Number.isNaN(number) ? '' : String(Math.round(number));
}
