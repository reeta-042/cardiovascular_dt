import React from 'react';
import { Pressable, View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import { useNavigation } from '@react-navigation/native';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import { ApiError } from '../../api/client';
import { getAnalysis, getReports } from '../../api/patients';
import { useAuthStore } from '../../store/authStore';
import { colors, fonts, radius, spacing } from '../../theme';
import type { AnalysisResponse, Prognosis, Report } from '../../types/api';
import {
  AppText,
  Button,
  Card,
  Divider,
  ErrorBlock,
  KeyValue,
  LoadingBlock,
  Screen,
  SectionHeader,
} from '../../components/ui';
import { BpCategoryBadge } from '../../components/BpCategoryBadge';
import { RedFlagBanner } from '../../components/RedFlagBanner';
import { ValidationBadge } from '../../components/ValidationBadge';
import { VitalsHero } from '../../components/VitalsHero';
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
  const today = new Date().toLocaleDateString(undefined, { weekday: 'long', day: 'numeric', month: 'long' });

  return (
    <Screen refreshing={analysisQuery.isFetching} onRefresh={refresh}>
      <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginTop: spacing.xs }}>
        <View style={{ flexDirection: 'row', alignItems: 'center' }}>
          <View style={{ width: 7, height: 7, borderRadius: 4, backgroundColor: colors.primary }} />
          <AppText variant="h3" style={{ marginLeft: 9, letterSpacing: -0.2 }}>
            CardioTwin
          </AppText>
        </View>
        <Pressable onPress={() => tabNavigation.navigate('ProfileStack')} hitSlop={8}>
          <View
            style={{
              width: 40,
              height: 40,
              borderRadius: 20,
              backgroundColor: colors.ink,
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <AppText variant="bodyStrong" color={colors.cream} style={{ fontSize: 13 }}>
              {initials(user?.full_name)}
            </AppText>
          </View>
        </Pressable>
      </View>

      <View style={{ marginTop: spacing.xxl, marginBottom: spacing.xl }}>
        <AppText variant="kicker" color={colors.muted} style={{ marginBottom: 8 }}>
          {today}
        </AppText>
        <AppText variant="display">
          Good morning,{'\n'}
          <AppText
            style={{
              fontFamily: fonts.serifItalic,
              fontSize: 40,
              lineHeight: 44,
              letterSpacing: -0.6,
              color: colors.primary,
            }}
          >
            {greetingName}.
          </AppText>
        </AppText>
      </View>

      {analysisQuery.isPending ? <LoadingBlock label="Reading your twin" /> : null}

      {analysisQuery.isError && !notFound ? (
        <ErrorBlock
          message={analysisQuery.error instanceof Error ? analysisQuery.error.message : 'Could not load your twin.'}
          onRetry={() => analysisQuery.refetch()}
        />
      ) : null}

      {notFound || (!analysisQuery.isPending && !report) ? (
        <>
          <View
            style={{
              backgroundColor: colors.panel,
              borderRadius: radius.xxl,
              padding: spacing.xl,
              marginBottom: spacing.md,
            }}
          >
            <AppText variant="kicker" color={colors.primary} style={{ marginBottom: 10 }}>
              Calibration needed
            </AppText>
            <AppText variant="h2" color={colors.cream} style={{ marginBottom: 8 }}>
              Give the twin its first reading
            </AppText>
            <AppText variant="small" color="rgba(244,239,230,0.62)" style={{ lineHeight: 20 }}>
              A cuff reading or imported EHR baseline is all it takes. After that, your twin updates with every
              measurement you share.
            </AppText>
            <Button
              label="Add your first reading"
              onPress={() => tabNavigation.navigate('EhrTab', { screen: 'EhrManualEntry' })}
              variant="danger"
              style={{ marginTop: spacing.lg }}
            />
          </View>
          <Card>
            <ChecklistStep index={1} title="Add an initial EHR or cuff BP" detail="A baseline prior is required before sensor predictions can update your twin." done={false} />
            <Divider style={{ marginVertical: spacing.md }} />
            <ChecklistStep index={2} title="Connect your wearable" detail="BLE capture arrives in the native build milestone. For now you can still use clinic readings." done={false} />
            <Divider style={{ marginVertical: spacing.md }} />
            <ChecklistStep index={3} title="View your twin" detail="Once a reading exists, your BP summary, trends and guidance appear here." done={false} />
          </Card>
        </>
      ) : null}

      {report ? (
        <>
          <RedFlagBanner flags={report.patient_summary?.red_flags} />

          <VitalsHero
            sbp={sbp}
            dbp={dbp}
            hr={hr}
            map={map}
            pp={pp}
            category={report.patient_summary?.bp_category}
            updatedAt={formatDateTime(report.generated_from_timestamp)}
            flagCount={report.patient_summary?.red_flags?.length || 0}
          />

          <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginTop: spacing.md }}>
            <View style={{ flexDirection: 'row', alignItems: 'center' }}>
              <BpCategoryBadge category={report.patient_summary?.bp_category} large />
            </View>
            <ValidationBadge compact />
          </View>

          <Card style={{ marginTop: spacing.md }}>
            <AppText variant="kicker" color={colors.muted} style={{ marginBottom: 8 }}>
              What this means
            </AppText>
            <AppText variant="body" color={colors.inkSoft} style={{ lineHeight: 23, fontSize: 15.5 }}>
              {report.patient_summary?.status_text}
            </AppText>
          </Card>

          <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.xs }}>
            <ActionTile
              icon="trending-up-outline"
              label="Trends"
              caption="24h / 7d / 30d"
              onPress={() => tabNavigation.navigate('TrendsTab', { screen: 'VitalsTrends' })}
            />
            <ActionTile
              icon="git-compare-outline"
              label="What-if"
              caption="Simulate a change"
              onPress={() => tabNavigation.navigate('AssistantTab', { screen: 'WhatIf' })}
            />
          </View>
          <View style={{ flexDirection: 'row', gap: spacing.sm, marginBottom: spacing.md }}>
            <ActionTile
              icon="watch-outline"
              label="Wearable"
              caption="Capture status"
              onPress={() => tabNavigation.navigate('WearableTab', { screen: 'WearableDashboard' })}
            />
            <ActionTile
              icon="document-text-outline"
              label="Records"
              caption="Labs & documents"
              onPress={() => tabNavigation.navigate('EhrTab', { screen: 'EhrRecords' })}
            />
          </View>

          <SectionHeader kicker="Everyday care" title="Daily guidance" subtitle="Deterministic, guideline-anchored lifestyle advice" />
          <GuidanceCard title="Diet & sodium" items={guidanceList(report.patient_summary?.guidance?.diet)} />
          <GuidanceCard title="Activity" items={guidanceList(report.patient_summary?.guidance?.activity)} />
          <GuidanceCard title="Monitoring" items={guidanceList(report.patient_summary?.guidance?.monitoring)} />

          {prognosis ? <PrognosisCard prognosis={prognosis} /> : null}

          <SectionHeader
            kicker="From your clinician"
            title="Shared scenarios"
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
                  style={({ pressed }) => ({
                    flexDirection: 'row',
                    alignItems: 'center',
                    paddingVertical: 13,
                    borderTopWidth: index === 0 ? 0 : 1,
                    borderTopColor: colors.line,
                    opacity: pressed ? 0.6 : 1,
                  })}
                >
                  <View
                    style={{
                      width: 30,
                      height: 30,
                      borderRadius: 15,
                      borderWidth: 1,
                      borderColor: colors.lineStrong,
                      alignItems: 'center',
                      justifyContent: 'center',
                      marginRight: 12,
                    }}
                  >
                    <AppText variant="small" color={colors.muted}>
                      {String(index + 1).padStart(2, '0')}
                    </AppText>
                  </View>
                  <View style={{ flex: 1 }}>
                    <AppText variant="bodyStrong">Scenario {index + 1}</AppText>
                    <AppText variant="small" color={colors.muted} style={{ marginTop: 2 }} numberOfLines={2}>
                      {scenario.clinician_notes || 'Open to view the clinician comparison.'}
                    </AppText>
                  </View>
                  <Ionicons name="chevron-forward" size={16} color={colors.mutedLight} />
                </Pressable>
              ))
            )}
          </Card>

          {report.notes && report.notes.length > 0 ? (
            <Card tone="flat">
              <AppText variant="small" color={colors.muted} style={{ lineHeight: 19 }}>
                {report.notes.join(' ')}
              </AppText>
            </Card>
          ) : null}
        </>
      ) : null}

      <AppText variant="micro" color={colors.mutedLight} style={{ textAlign: 'center', marginTop: spacing.xl, lineHeight: 15 }}>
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
          width: 30,
          height: 30,
          borderRadius: 15,
          borderWidth: 1,
          borderColor: done ? colors.success : colors.lineStrong,
          backgroundColor: done ? colors.successSoft : 'transparent',
          alignItems: 'center',
          justifyContent: 'center',
          marginRight: 12,
        }}
      >
        <AppText variant="small" color={done ? colors.success : colors.muted}>
          {done ? '\u2713' : String(index)}
        </AppText>
      </View>
      <View style={{ flex: 1 }}>
        <AppText variant="bodyStrong">{title}</AppText>
        <AppText variant="small" color={colors.muted} style={{ marginTop: 3, lineHeight: 18 }}>
          {detail}
        </AppText>
      </View>
    </View>
  );
}

function ActionTile({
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
        flex: 1,
        backgroundColor: colors.surface,
        borderWidth: 1,
        borderColor: colors.line,
        borderRadius: radius.lg,
        padding: 14,
        marginBottom: spacing.sm,
        opacity: pressed ? 0.7 : 1,
      })}
    >
      <View
        style={{
          width: 34,
          height: 34,
          borderRadius: 17,
          backgroundColor: colors.surfaceSunken,
          alignItems: 'center',
          justifyContent: 'center',
          marginBottom: 12,
        }}
      >
        <Ionicons name={icon} size={16} color={colors.inkSoft} />
      </View>
      <AppText variant="bodyStrong">{label}</AppText>
      <AppText variant="micro" color={colors.muted} style={{ marginTop: 3 }}>
        {caption}
      </AppText>
    </Pressable>
  );
}

function GuidanceCard({ title, items }: { title: string; items: string[] }) {
  if (items.length === 0) return null;
  return (
    <Card>
      <View style={{ flexDirection: 'row', alignItems: 'baseline', justifyContent: 'space-between', marginBottom: spacing.sm }}>
        <AppText variant="h3">{title}</AppText>
        <AppText variant="micro" color={colors.mutedLight}>
          {String(items.length).padStart(2, '0')}
        </AppText>
      </View>
      {items.map((item, index) => (
        <View key={String(index)} style={{ flexDirection: 'row', marginBottom: 7 }}>
          <View style={{ width: 4, height: 4, borderRadius: 2, backgroundColor: colors.primary, marginTop: 7, marginRight: 9 }} />
          <AppText variant="small" color={colors.inkSoft} style={{ flex: 1, lineHeight: 20 }}>
            {item}
          </AppText>
        </View>
      ))}
    </Card>
  );
}

function PrognosisCard({ prognosis }: { prognosis: Prognosis }) {
  const ready = prognosis.status === 'ready' && typeof prognosis.progression_probability === 'number';
  const pct = ready ? Number(prognosis.progression_probability) * 100 : null;
  return (
    <Card style={{ marginTop: spacing.sm }}>
      <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
        <AppText variant="h3">Progression outlook</AppText>
        <ValidationBadge compact />
      </View>
      {ready && pct !== null ? (
        <>
          <View style={{ flexDirection: 'row', alignItems: 'flex-end', marginTop: spacing.md }}>
            <AppText style={{ fontFamily: fonts.semibold, fontSize: 44, letterSpacing: -1.8, color: colors.warn, fontVariant: ['tabular-nums'] }}>
              {pct.toFixed(1)}
            </AppText>
            <AppText variant="small" color={colors.muted} style={{ marginBottom: 8, marginLeft: 3 }}>
              % over the modelled horizon
            </AppText>
          </View>
          <View style={{ height: 3, borderRadius: 2, backgroundColor: colors.surfaceSunken, marginTop: spacing.sm, marginBottom: spacing.md, overflow: 'hidden' }}>
            <View style={{ width: Math.min(100, Math.max(2, pct)) + '%', height: 3, backgroundColor: colors.warn }} />
          </View>
          <KeyValue label="Visits used" value={String(prognosis.visits_used || '--')} />
        </>
      ) : (
        <AppText variant="small" color={colors.muted} style={{ marginTop: 8, lineHeight: 19 }}>
          {prognosis.reason || prognosis.note || 'Not enough longitudinal visits to estimate progression yet.'}
        </AppText>
      )}
      {prognosis.history_caveat ? (
        <AppText variant="micro" color={colors.mutedLight} style={{ marginTop: 8 }}>
          {prognosis.history_caveat}
        </AppText>
      ) : null}
    </Card>
  );
}
