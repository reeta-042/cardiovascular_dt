import React from 'react';
import { Pressable, View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import { useNavigation } from '@react-navigation/native';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { ApiError } from '../../api/client';
import { getAnalysis, getReports } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import type { AnalysisResponse, Prognosis, Report } from '../../types/api';
import {
  AppText,
  Button,
  Card,
  Divider,
  EmptyState,
  ErrorBlock,
  KeyValue,
  LoadingBlock,
  Screen,
  SectionHeader,
} from '../../components/ui';
import { BpCategoryBadge } from '../../components/BpCategoryBadge';
import { RedFlagBanner } from '../../components/RedFlagBanner';
import { MetricTile } from '../../components/MetricTile';
import { ValidationBadge } from '../../components/ValidationBadge';
import { formatDateTime, initials } from '../../lib/format';
import type { PatientHomeStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<PatientHomeStackParamList, 'PatientHome'>;

function fieldValue(report: Report, group: 'pressure' | 'theta', key: string): number | null {
  const field = report[group] ? report[group][key] : null;
  if (!field || field.value === null || field.value === undefined) return null;
  const value = Number(field.value);
  return Number.isNaN(value) ? null : value;
}

function guidanceList(value: unknown): string[] {
  if (!value) return [];
  if (Array.isArray(value)) return value.map((item) => String(item));
  if (typeof value === 'string') return [value];
  if (typeof value === 'object') {
    const record = value as Record<string, unknown>;
    if (Array.isArray(record.recommendations)) return record.recommendations.map(String);
    if (typeof record.text === 'string') return [record.text];
  }
  return [];
}

export function PatientHomeScreen({ navigation }: Props) {
  const user = useAuthStore((s) => s.user);
  const patientId = useAuthStore((s) => s.patientId);
  const tabNavigation = useNavigation<any>();

  const analysisQuery = useQuery({
    queryKey: ['analysis', patientId],
    queryFn: () => getAnalysis(patientId as string),
    enabled: !!patientId,
    retry: (count, error) => {
      if (error instanceof ApiError && error.status === 404) return false;
      return count < 2;
    },
  });

  const reportsQuery = useQuery({
    queryKey: ['reports', patientId],
    queryFn: () => getReports(patientId as string),
    enabled: !!patientId,
  });

  const refresh = () => {
    void analysisQuery.refetch();
    void reportsQuery.refetch();
  };

  const analysis = analysisQuery.data as AnalysisResponse | undefined;
  const report = analysis?.report || reportsQuery.data?.report || null;
  const prognosis = analysis?.prognosis;
  const promoted = reportsQuery.data?.promoted_scenarios || [];
  const notFound = analysisQuery.error instanceof ApiError && analysisQuery.error.status === 404;

  const sbp = report ? fieldValue(report, 'pressure', 'SBP') : null;
  const dbp = report ? fieldValue(report, 'pressure', 'DBP') : null;
  const map = report ? fieldValue(report, 'pressure', 'MAP') : null;
  const pp = report ? fieldValue(report, 'pressure', 'PP') : null;
  const hr = report ? fieldValue(report, 'theta', 'HR') : null;

  const greetingName = user?.full_name ? user.full_name.split(' ')[0] : 'there';

  return (
    <Screen refreshing={analysisQuery.isFetching} onRefresh={refresh}>
      <View style={{ flexDirection: 'row', alignItems: 'center', marginTop: spacing.sm, marginBottom: spacing.lg }}>
        <View
          style={{
            width: 44,
            height: 44,
            borderRadius: 22,
            backgroundColor: colors.primary,
            alignItems: 'center',
            justifyContent: 'center',
            marginRight: spacing.md,
          }}
        >
          <AppText variant="bodyStrong" color={colors.white}>
            {initials(user?.full_name)}
          </AppText>
        </View>
        <View style={{ flex: 1 }}>
          <AppText variant="small" color={colors.muted}>
            Your digital twin
          </AppText>
          <AppText variant="h2">Hi, {greetingName}</AppText>
        </View>
        <Pressable
          onPress={() => tabNavigation.navigate('ProfileStack')}
          style={{
            paddingHorizontal: 12,
            paddingVertical: 8,
            borderRadius: radius.pill,
            backgroundColor: colors.surface,
            borderWidth: 1,
            borderColor: colors.line,
          }}
        >
          <AppText variant="small" color={colors.inkSoft}>
            Profile
          </AppText>
        </Pressable>
      </View>

      {analysisQuery.isPending ? <LoadingBlock label="Loading your twin..." /> : null}

      {analysisQuery.isError && !notFound ? (
        <ErrorBlock
          message={analysisQuery.error instanceof Error ? analysisQuery.error.message : 'Could not load your twin.'}
          onRetry={() => analysisQuery.refetch()}
        />
      ) : null}

      {notFound || (!analysisQuery.isPending && !report) ? (
        <>
          <EmptyState
            title="Start your digital twin"
            message="Complete these steps once. Your clinician can see every reading you share."
            action={
              <Button
                label="Add your first EHR or cuff reading"
                onPress={() => tabNavigation.navigate('EhrTab', { screen: 'EhrManualEntry' })}
              />
            }
          />
          <Card style={{ marginTop: spacing.md }}>
            <ChecklistStep index={1} title="Add an initial EHR or cuff BP" detail="A baseline prior is required before sensor predictions can update your twin." done={false} />
            <Divider style={{ marginVertical: spacing.sm }} />
            <ChecklistStep index={2} title="Connect your wearable" detail="BLE capture arrives in the native build milestone. For now you can still use clinic readings." done={false} />
            <Divider style={{ marginVertical: spacing.sm }} />
            <ChecklistStep index={3} title="View your twin" detail="Once a reading exists, your BP summary, trends and guidance appear here." done={false} />
          </Card>
        </>
      ) : null}

      {report ? (
        <>
          <RedFlagBanner flags={report.patient_summary?.red_flags} />

          <Card tone="primary" style={{ marginTop: spacing.xs }}>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'flex-start' }}>
              <View style={{ flex: 1 }}>
                <AppText variant="tiny" color={colors.primary} style={{ textTransform: 'uppercase' }}>
                  Estimated blood pressure
                </AppText>
                <View style={{ flexDirection: 'row', alignItems: 'flex-end', marginTop: 6 }}>
                  <AppText variant="hero" color={colors.primaryDark}>
                    {sbp !== null ? Math.round(sbp) : '--'}
                  </AppText>
                  <AppText variant="title" color={colors.muted} style={{ marginHorizontal: 3, marginBottom: 6 }}>
                    /
                  </AppText>
                  <AppText variant="hero" color={colors.primaryDark}>
                    {dbp !== null ? Math.round(dbp) : '--'}
                  </AppText>
                  <AppText variant="small" color={colors.muted} style={{ marginBottom: 8, marginLeft: 4 }}>
                    mmHg
                  </AppText>
                </View>
              </View>
              <BpCategoryBadge category={report.patient_summary?.bp_category} large />
            </View>

            <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.md }}>
              <MetricTile label="MAP" value={map !== null ? String(Math.round(map)) : '--'} unit="mmHg" hint="Validated" validated />
              <MetricTile label="Pulse pressure" value={pp !== null ? String(Math.round(pp)) : '--'} unit="mmHg" hint="Validated" validated />
              <MetricTile label="Heart rate" value={hr !== null ? String(Math.round(hr)) : '--'} unit="bpm" hint="Validated" validated />
            </View>

            <AppText variant="tiny" color={colors.muted} style={{ marginTop: spacing.md }}>
              Updated {formatDateTime(report.generated_from_timestamp)}
            </AppText>
          </Card>

          <Card>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: spacing.sm }}>
              <AppText variant="h3">What this means</AppText>
              <ValidationBadge compact />
            </View>
            <AppText variant="body" color={colors.inkSoft} style={{ lineHeight: 22 }}>
              {report.patient_summary?.status_text}
            </AppText>
          </Card>

          <View style={{ flexDirection: 'row', gap: spacing.sm, marginBottom: spacing.md }}>
            <ActionTile label="Trends" caption="24h / 7d / 30d" onPress={() => tabNavigation.navigate('TrendsTab', { screen: 'VitalsTrends' })} />
            <ActionTile label="What-if" caption="Simulate a change" onPress={() => tabNavigation.navigate('AssistantTab', { screen: 'WhatIf' })} />
          </View>
          <View style={{ flexDirection: 'row', gap: spacing.sm, marginBottom: spacing.md }}>
            <ActionTile label="Wearable" caption="Capture status" onPress={() => tabNavigation.navigate('WearableTab', { screen: 'WearableDashboard' })} />
            <ActionTile label="EHR records" caption="Labs & documents" onPress={() => tabNavigation.navigate('EhrTab', { screen: 'EhrRecords' })} />
          </View>

          <SectionHeader title="Daily guidance" subtitle="Deterministic, guideline-anchored lifestyle advice" />
          <GuidanceCard title="Diet & sodium" items={guidanceList(report.patient_summary?.guidance?.diet)} />
          <GuidanceCard title="Activity" items={guidanceList(report.patient_summary?.guidance?.activity)} />
          <GuidanceCard title="Monitoring" items={guidanceList(report.patient_summary?.guidance?.monitoring)} />

          {prognosis ? <PrognosisCard prognosis={prognosis} /> : null}

          <SectionHeader
            title="Shared by your clinician"
            subtitle={promoted.length + ' promoted scenario' + (promoted.length === 1 ? '' : 's')}
          />
          <Card>
            {promoted.length === 0 ? (
              <AppText variant="small" color={colors.muted}>
                No clinical scenarios have been shared with you yet.
              </AppText>
            ) : (
              promoted.slice(0, 3).map((scenario, index) => (
                <Pressable
                  key={scenario.scenario_id}
                  onPress={() =>
                    navigation.navigate('ScenarioDetail', {
                      scenarioId: scenario.scenario_id,
                      title: 'Shared scenario',
                    })
                  }
                  style={{
                    paddingVertical: spacing.sm,
                    borderTopWidth: index === 0 ? 0 : 1,
                    borderTopColor: colors.line,
                  }}
                >
                  <AppText variant="bodyStrong">Scenario {index + 1}</AppText>
                  <AppText variant="small" color={colors.muted} style={{ marginTop: 2 }} numberOfLines={2}>
                    {scenario.clinician_notes || 'Open to view the clinician comparison.'}
                  </AppText>
                </Pressable>
              ))
            )}
          </Card>

          {report.notes && report.notes.length > 0 ? (
            <Card tone="flat">
              <AppText variant="small" color={colors.muted} style={{ lineHeight: 18 }}>
                {report.notes.join(' ')}
              </AppText>
            </Card>
          ) : null}
        </>
      ) : null}

      <AppText variant="tiny" color={colors.muted} style={{ textAlign: 'center', marginTop: spacing.md, lineHeight: 16 }}>
        Hemodynamic estimates are decision support, not a diagnosis or treatment recommendation.
      </AppText>
    </Screen>
  );
}

function ChecklistStep({ index, title, detail, done }: { index: number; title: string; detail: string; done: boolean }) {
  return (
    <View style={{ flexDirection: 'row' }}>
      <View
        style={{
          width: 26,
          height: 26,
          borderRadius: 13,
          backgroundColor: done ? colors.successSoft : colors.surfaceAlt,
          alignItems: 'center',
          justifyContent: 'center',
          marginRight: spacing.md,
        }}
      >
        <AppText variant="small" color={done ? colors.success : colors.muted}>
          {done ? '\u2713' : String(index)}
        </AppText>
      </View>
      <View style={{ flex: 1 }}>
        <AppText variant="bodyStrong">{title}</AppText>
        <AppText variant="small" color={colors.muted} style={{ marginTop: 2, lineHeight: 18 }}>
          {detail}
        </AppText>
      </View>
    </View>
  );
}

function ActionTile({ label, caption, onPress }: { label: string; caption: string; onPress: () => void }) {
  return (
    <Pressable
      onPress={onPress}
      style={{
        flex: 1,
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
      <AppText variant="tiny" color={colors.muted} style={{ marginTop: 3 }}>
        {caption}
      </AppText>
    </Pressable>
  );
}

function GuidanceCard({ title, items }: { title: string; items: string[] }) {
  if (items.length === 0) return null;
  return (
    <Card>
      <AppText variant="h3" style={{ marginBottom: spacing.sm }}>
        {title}
      </AppText>
      {items.map((item, index) => (
        <View key={String(index)} style={{ flexDirection: 'row', marginBottom: 6 }}>
          <AppText variant="small" color={colors.primary} style={{ marginRight: 6 }}>
            {'\u2022'}
          </AppText>
          <AppText variant="small" color={colors.inkSoft} style={{ flex: 1, lineHeight: 19 }}>
            {item}
          </AppText>
        </View>
      ))}
    </Card>
  );
}

function PrognosisCard({ prognosis }: { prognosis: Prognosis }) {
  const ready = prognosis.status === 'ready' && typeof prognosis.progression_probability === 'number';
  return (
    <Card tone={ready ? 'default' : 'flat'}>
      <View style={{ flexDirection: 'row', justifyContent: 'space-between' }}>
        <AppText variant="h3">Progression outlook</AppText>
        <ValidationBadge compact />
      </View>
      {ready ? (
        <>
          <KeyValue
            label="Progression probability"
            value={(Number(prognosis.progression_probability) * 100).toFixed(1) + '%'}
            tone={colors.warn}
          />
          <KeyValue label="Visits used" value={String(prognosis.visits_used || '--')} />
        </>
      ) : (
        <AppText variant="small" color={colors.muted} style={{ marginTop: 6, lineHeight: 19 }}>
          {prognosis.reason || prognosis.note || 'Not enough longitudinal visits to estimate progression yet.'}
        </AppText>
      )}
      {prognosis.history_caveat ? (
        <AppText variant="tiny" color={colors.muted} style={{ marginTop: 6 }}>
          {prognosis.history_caveat}
        </AppText>
      ) : null}
    </Card>
  );
}
