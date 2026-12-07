import React, { useState } from 'react';
import { View } from 'react-native';
import { useMutation, useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import { getScenarioChart, runWhatIf, sendAssistantMessage } from '../../api/assistant';
import { getAnalysis } from '../../api/patients';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, fonts, radius, spacing } from '../../theme';
import type { AssistantMessage, ChartResponse, WhatIfScenario } from '../../types/api';
import { AppText, Button, Card, Chip, ErrorBlock, LoadingBlock, Screen, SectionHeader, TextField } from '../../components/ui';
import { ScreenIntro } from '../../components/ScreenIntro';
import { HypotheticalBanner } from '../../components/HypotheticalBanner';
import { WaveformChart } from '../../components/WaveformChart';
import { MarkdownText } from '../../components/MarkdownText';
import type { AssistantStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<AssistantStackParamList, 'WhatIf'>;

interface ChatEntry {
  role: 'user' | 'assistant';
  text: string;
}

const presets = [
  { label: '120/80', sbp: '120', dbp: '80' },
  { label: '130/85', sbp: '130', dbp: '85' },
  { label: '140/90', sbp: '140', dbp: '90' },
];

export function WhatIfScreen(_props: Props) {
  const patientId = useAuthStore((s) => s.patientId);
  const analysis = useQuery({
    queryKey: ['analysis', patientId],
    queryFn: () => getAnalysis(patientId as string),
    enabled: !!patientId,
  });

  const report = analysis.data?.report;
  const [sbp, setSbp] = useState<string | null>(null);
  const [dbp, setDbp] = useState<string | null>(null);
  const [heartRate, setHeartRate] = useState<string | null>(null);
  const [strokeVolume, setStrokeVolume] = useState<string | null>(null);
  const sbpValue = sbp ?? roundText(report?.pressure?.SBP?.value);
  const dbpValue = dbp ?? roundText(report?.pressure?.DBP?.value);
  const heartRateValue = heartRate ?? roundText(report?.theta?.HR?.value);
  const strokeVolumeValue = strokeVolume ?? roundText(report?.theta?.SV?.value);
  const [scenario, setScenario] = useState<WhatIfScenario | null>(null);
  const [chart, setChart] = useState<ChartResponse | null>(null);
  const [chatInput, setChatInput] = useState('');
  const [chat, setChat] = useState<ChatEntry[]>([]);
  const [error, setError] = useState<string | null>(null);

  const scenarioMutation = useMutation({
    mutationFn: async () => {
      if (!patientId) throw new Error('No patient selected.');
      const baseline = analysis.data?.report;
      const changes: { parameter: string; mode: 'set'; value: number }[] = [];
      const baseSbp = baseline?.pressure?.SBP?.value;
      const baseDbp = baseline?.pressure?.DBP?.value;
      const baseHr = baseline?.theta?.HR?.value;
      const baseSv = baseline?.theta?.SV?.value;
      if (baseSbp === undefined || baseSbp === null) throw new Error('Your twin needs a baseline reading before simulating.');
      if (sbpValue !== '' && Number(sbpValue) !== Math.round(Number(baseSbp))) {
        changes.push({ parameter: 'sbp', mode: 'set', value: Number(sbpValue) });
      }
      if (dbpValue !== '' && baseDbp !== undefined && baseDbp !== null && Number(dbpValue) !== Math.round(Number(baseDbp))) {
        changes.push({ parameter: 'dbp', mode: 'set', value: Number(dbpValue) });
      }
      if (heartRateValue !== '' && baseHr !== undefined && baseHr !== null && Number(heartRateValue) !== Math.round(Number(baseHr))) {
        changes.push({ parameter: 'heart_rate', mode: 'set', value: Number(heartRateValue) });
      }
      if (strokeVolumeValue !== '' && baseSv !== undefined && baseSv !== null && Number(strokeVolumeValue) !== Math.round(Number(baseSv))) {
        changes.push({ parameter: 'stroke_volume_ml', mode: 'set', value: Number(strokeVolumeValue) });
      }
      if (changes.length === 0) throw new Error('Change at least one parameter to run a simulation.');
      const result = await runWhatIf(patientId, changes);
      const chartResult = await getScenarioChart(patientId, result.chart_id);
      return { result, chartResult };
    },
    onSuccess: (data) => {
      setScenario(data.result);
      setChart(data.chartResult);
      setError(null);
    },
    onError: (err) => setError(err instanceof ApiError ? err.message : err instanceof Error ? err.message : 'Simulation failed.'),
  });

  const chatMutation = useMutation({
    mutationFn: (text: string) => sendAssistantMessage(patientId as string, text),
    onSuccess: (data: AssistantMessage) => {
      setChat((prev) => [...prev, { role: 'assistant', text: data.text }]);
    },
    onError: (err) => {
      setChat((prev) => [
        ...prev,
        { role: 'assistant', text: err instanceof ApiError ? err.message : 'The assistant is unavailable right now.' },
      ]);
    },
  });

  const send = () => {
    const text = chatInput.trim();
    if (!text) return;
    setChat((prev) => [...prev, { role: 'user', text }]);
    setChatInput('');
    chatMutation.mutate(text);
  };

  const baselinePressure = ((scenario?.baseline as any)?.pressures || {}) as Record<string, number>;
  const scenarioPressure = (scenario?.scenario as any)?.pressures || {};

  return (
    <Screen>
      <ScreenIntro
        kicker="Assistant"
        title="What if"
        subtitle="Move one variable and see how the model answers. These are simulations, not predictions."
      />
      <HypotheticalBanner text="Hypothetical simulation only · not a treatment recommendation. R, C and SV are unvalidated research estimates." />

      <SectionHeader kicker="Parameters" title="Run a simulation" subtitle="Prefilled from your current twin" />
      <Card>
        {analysis.isPending ? <LoadingBlock label="Loading baseline" /> : null}
        {analysis.isError ? <ErrorBlock message={(analysis.error as Error).message} onRetry={() => analysis.refetch()} /> : null}
        <AppText variant="kicker" color={colors.muted} style={{ marginBottom: 2 }}>
          Quick targets
        </AppText>
        <View style={{ flexDirection: 'row', flexWrap: 'wrap', marginTop: spacing.xs }}>
          {presets.map((preset) => (
            <Chip
              key={preset.label}
              label={preset.label}
              onPress={() => {
                setSbp(preset.sbp);
                setDbp(preset.dbp);
              }}
            />
          ))}
        </View>
        <View style={{ flexDirection: 'row', gap: spacing.sm }}>
          <TextField label="SBP · mmHg" value={sbpValue} onChangeText={setSbp} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
          <TextField label="DBP · mmHg" value={dbpValue} onChangeText={setDbp} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
        </View>
        <View style={{ flexDirection: 'row', gap: spacing.sm }}>
          <TextField label="Heart rate · bpm" value={heartRateValue} onChangeText={setHeartRate} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
          <TextField label="Stroke volume · mL" value={strokeVolumeValue} onChangeText={setStrokeVolume} keyboardType="number-pad" containerStyle={{ flex: 1 }} />
        </View>
        {error ? (
          <AppText variant="small" color={colors.danger} style={{ marginBottom: spacing.sm }}>
            {error}
          </AppText>
        ) : null}
        <Button label="Run simulation" onPress={() => scenarioMutation.mutate()} loading={scenarioMutation.isPending} />
      </Card>

      {scenario ? (
        <>
          <SectionHeader kicker="Result" title="Baseline vs scenario" subtitle="Exact solver output" />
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
              <View style={{ flexDirection: 'row', alignItems: 'center' }}>
                <View style={{ width: 14, height: 2, backgroundColor: 'rgba(244,239,230,0.4)', marginRight: 5 }} />
                <AppText variant="micro" color="rgba(244,239,230,0.4)">
                  now
                </AppText>
                <View style={{ width: 14, height: 2, backgroundColor: '#FF8B97', marginLeft: 10, marginRight: 5 }} />
                <AppText variant="micro" color="rgba(244,239,230,0.4)">
                  scenario
                </AppText>
              </View>
            </View>
            {['SBP', 'DBP', 'MAP', 'PP'].map((key, index) => (
              <View
                key={key}
                style={{
                  flexDirection: 'row',
                  alignItems: 'baseline',
                  paddingVertical: 11,
                  borderTopWidth: index === 0 ? 0 : 1,
                  borderTopColor: colors.panelLine,
                }}
              >
                <AppText variant="small" color="rgba(244,239,230,0.5)" style={{ width: 52 }}>
                  {key}
                </AppText>
                <AppText
                  style={{
                    fontFamily: fonts.semibold,
                    fontSize: 20,
                    color: 'rgba(244,239,230,0.55)',
                    fontVariant: ['tabular-nums'],
                    width: 74,
                  }}
                >
                  {baselinePressure[key] !== undefined ? Number(baselinePressure[key]).toFixed(1) : '--'}
                </AppText>
                <Ionicons name="arrow-forward" size={14} color="rgba(244,239,230,0.3)" style={{ marginHorizontal: 8 }} />
                <AppText
                  style={{
                    fontFamily: fonts.semibold,
                    fontSize: 22,
                    letterSpacing: -0.6,
                    color: '#FF8B97',
                    fontVariant: ['tabular-nums'],
                  }}
                >
                  {scenarioPressure[key] !== undefined ? Number(scenarioPressure[key]).toFixed(1) : '--'}
                </AppText>
              </View>
            ))}
          </View>

          <Card>
            <MarkdownText text={scenario.explanation} variant="small" color={colors.inkSoft} style={{ lineHeight: 21 }} />
            {scenario.warnings && scenario.warnings.length > 0 ? (
              <View style={{ marginTop: spacing.sm }}>
                {scenario.warnings.map((warning) => (
                  <View key={warning} style={{ flexDirection: 'row', marginTop: 4 }}>
                    <View style={{ width: 4, height: 4, borderRadius: 2, backgroundColor: colors.warn, marginTop: 7, marginRight: 8 }} />
                    <AppText variant="micro" color={colors.warn} style={{ flex: 1, lineHeight: 16 }}>
                      {warning}
                    </AppText>
                  </View>
                ))}
              </View>
            ) : null}
          </Card>

          {chart && chart.series.length > 0 ? (
            <Card>
              <AppText variant="h3" style={{ marginBottom: spacing.sm }}>
                Aortic pressure · P(t)
              </AppText>
              {chart.series.map((item, index) => (
                <View key={item.name || 'series-' + String(index)} style={{ marginBottom: spacing.md }}>
                  <View style={{ flexDirection: 'row', alignItems: 'center', marginBottom: 4 }}>
                    <View
                      style={{
                        width: 16,
                        height: 2,
                        borderRadius: 1,
                        backgroundColor: item.name === 'scenario' ? colors.accent : colors.primary,
                        marginRight: 6,
                      }}
                    />
                    <AppText variant="micro" color={colors.muted}>
                      {item.name === 'scenario' ? 'Scenario' : 'Baseline'}
                    </AppText>
                  </View>
                  <WaveformChart x={item.x} y={item.y} color={item.name === 'scenario' ? colors.accent : colors.primary} height={130} />
                </View>
              ))}
            </Card>
          ) : null}
        </>
      ) : null}

      <SectionHeader kicker="Conversation" title="Ask the assistant" subtitle="Describe a change in plain language" />
      <Card>
        <View style={{ minHeight: 40 }}>
          {chat.length === 0 ? (
            <View style={{ flexDirection: 'row', alignItems: 'flex-start' }}>
              <Ionicons name="sparkles-outline" size={15} color={colors.mutedLight} style={{ marginTop: 2, marginRight: 8 }} />
              <AppText variant="small" color={colors.muted} style={{ flex: 1, lineHeight: 20 }}>
                Try “What if my blood pressure were 120/80?” or “Show my current summary.” Medication and diagnosis
                questions return a safe unsupported response.
              </AppText>
            </View>
          ) : (
            chat.map((entry, index) => (
              <View
                key={String(index)}
                style={{
                  alignSelf: entry.role === 'user' ? 'flex-end' : 'flex-start',
                  backgroundColor: entry.role === 'user' ? colors.ink : colors.surfaceAlt,
                  borderRadius: radius.lg,
                  borderBottomRightRadius: entry.role === 'user' ? 5 : radius.lg,
                  borderBottomLeftRadius: entry.role === 'assistant' ? 5 : radius.lg,
                  paddingHorizontal: 13,
                  paddingVertical: 10,
                  marginBottom: spacing.sm,
                  maxWidth: '88%',
                }}
              >
                {entry.role === 'assistant' ? (
                  <MarkdownText text={entry.text} variant="small" color={colors.inkSoft} style={{ lineHeight: 19 }} />
                ) : (
                  <AppText variant="small" color={colors.cream} style={{ lineHeight: 19 }}>
                    {entry.text}
                  </AppText>
                )}
              </View>
            ))
          )}
        </View>
        <TextField
          value={chatInput}
          onChangeText={setChatInput}
          placeholder="Type a what-if question"
          multiline
          containerStyle={{ marginTop: spacing.sm, marginBottom: spacing.sm }}
        />
        <Button label="Send" size="sm" onPress={send} loading={chatMutation.isPending} fullWidth={false} />
      </Card>
    </Screen>
  );
}

function roundText(value: unknown): string {
  if (value === undefined || value === null) return '';
  const number = Number(value);
  return Number.isNaN(number) ? '' : String(Math.round(number));
}
