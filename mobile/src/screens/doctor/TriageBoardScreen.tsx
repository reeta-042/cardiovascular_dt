import React, { useState } from 'react';
import { Pressable, ScrollView, View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import { getTriage, listHospitals } from '../../api/hospitals';
import { useAuthStore } from '../../store/authStore';
import { colors, fonts, radius, spacing } from '../../theme';
import type { TriageItem } from '../../types/api';
import { AppText, Card, Chip, EmptyState, ErrorBlock, LoadingBlock, Screen } from '../../components/ui';
import { ScreenIntro } from '../../components/ScreenIntro';
import { BpCategoryBadge } from '../../components/BpCategoryBadge';
import { initials, relativeTime } from '../../lib/format';
import type { TriageStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<TriageStackParamList, 'TriageBoard'>;

const filters = [
  { key: 'all', label: 'All' },
  { key: 'alerts', label: 'Alerts' },
  { key: 'Hypertensive Crisis', label: 'Crisis' },
  { key: 'Hypertension Stage 2', label: 'Stage 2' },
  { key: 'Hypertension Stage 1', label: 'Stage 1' },
  { key: 'Elevated', label: 'Elevated' },
  { key: 'Normal', label: 'Normal' },
  { key: 'Unknown', label: 'Unknown' },
];

export function TriageBoardScreen({ navigation }: Props) {
  const activeHospitalId = useAuthStore((s) => s.activeHospitalId);
  const setActiveHospital = useAuthStore((s) => s.setActiveHospital);
  const user = useAuthStore((s) => s.user);
  const [filter, setFilter] = useState('all');
  const [mineOnly, setMineOnly] = useState(false);

  const hospitalsQuery = useQuery({ queryKey: ['hospitals'], queryFn: listHospitals });
  const hospitalId = activeHospitalId || hospitalsQuery.data?.[0]?.hospital_id || null;

  const triageQuery = useQuery({
    queryKey: ['triage', hospitalId, filter, mineOnly],
    queryFn: () =>
      getTriage(hospitalId as string, {
        assignedToMe: mineOnly,
        alertOnly: filter === 'alerts',
        riskCategory: filter !== 'all' && filter !== 'alerts' ? filter : undefined,
        limit: 100,
      }),
    enabled: !!hospitalId,
  });

  const data = triageQuery.data;
  const hospitals = hospitalsQuery.data || [];
  const hospital = hospitals.find((h) => h.hospital_id === hospitalId);
  const role = user?.memberships.find((m) => m.hospital_id === hospitalId)?.role;

  return (
    <Screen refreshing={triageQuery.isFetching} onRefresh={() => triageQuery.refetch()}>
      <ScreenIntro
        kicker={hospital ? hospital.name : 'Hospital workspace'}
        title="Triage"
        subtitle="Live pressure categories and alerts across your panel."
        action={
          <View
            style={{
              width: 42,
              height: 42,
              borderRadius: 21,
              backgroundColor: colors.ink,
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <AppText variant="bodyStrong" color={colors.cream} style={{ fontSize: 13 }}>
              {initials(user?.full_name || user?.email)}
            </AppText>
          </View>
        }
      />

      {hospitals.length > 1 ? (
        <ScrollView horizontal showsHorizontalScrollIndicator={false} style={{ marginBottom: spacing.sm, marginHorizontal: -spacing.lg }} contentContainerStyle={{ paddingHorizontal: spacing.lg }}>
          {hospitals.map((item) => (
            <Chip
              key={item.hospital_id}
              label={item.name}
              selected={item.hospital_id === hospitalId}
              onPress={() => setActiveHospital(item.hospital_id)}
            />
          ))}
        </ScrollView>
      ) : null}

      {!hospitalId && hospitalsQuery.isPending ? <LoadingBlock label="Loading hospital" /> : null}
      {!hospitalId && !hospitalsQuery.isPending ? (
        <EmptyState title="No hospital workspace" message="Join or create a hospital to view the triage board." />
      ) : null}

      {data ? (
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
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
            <AppText variant="kicker" color="rgba(244,239,230,0.45)">
              Triage load
            </AppText>
            <View style={{ flexDirection: 'row', alignItems: 'center' }}>
              <View style={{ width: 6, height: 6, borderRadius: 3, backgroundColor: '#FF8B97', marginRight: 6 }} />
              <AppText variant="micro" color="rgba(244,239,230,0.5)">
                {data.patients.length} in view
              </AppText>
            </View>
          </View>

          <View style={{ flexDirection: 'row', marginTop: spacing.lg, flexWrap: 'wrap' }}>
            <Kpi label="Alerts" value={data.emergency_alert_count} tone="#FF8B97" first />
            <Kpi label="Crisis" value={data.crisis_count} tone="#FF8B97" />
            <Kpi label="Stage 2" value={data.stage_2_count} tone="#F2A56A" />
            <Kpi label="Stage 1" value={data.stage_1_count} tone="#EEC37C" />
            <Kpi label="Elevated" value={data.elevated_count} tone="#BFD8D2" />
            <Kpi label="Normal" value={data.normal_count} tone="#8FD9B6" />
          </View>

          <View style={{ flexDirection: 'row', alignItems: 'center', marginTop: spacing.lg, paddingTop: spacing.md, borderTopWidth: 1, borderTopColor: colors.panelLine }}>
            <AppText variant="micro" color="rgba(244,239,230,0.42)" style={{ flex: 1 }}>
              {role ? role.replace('_', ' ') : 'clinician'}
            </AppText>
            <AppText variant="micro" color="rgba(244,239,230,0.42)">
              {'live board'}
            </AppText>
          </View>
        </View>
      ) : null}

      <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginTop: spacing.sm, marginBottom: spacing.sm }}>
        <AppText variant="bodyStrong">My patients only</AppText>
        <Pressable
          onPress={() => setMineOnly((value) => !value)}
          accessibilityRole="switch"
          accessibilityState={{ checked: mineOnly }}
          style={{
            width: 48,
            height: 28,
            borderRadius: 14,
            padding: 3,
            backgroundColor: mineOnly ? colors.ink : colors.surfaceSunken,
            borderWidth: 1,
            borderColor: mineOnly ? colors.ink : colors.line,
            alignItems: mineOnly ? 'flex-end' : 'flex-start',
            justifyContent: 'center',
          }}
        >
          <View style={{ width: 20, height: 20, borderRadius: 10, backgroundColor: mineOnly ? colors.cream : colors.surface, borderWidth: 1, borderColor: mineOnly ? colors.cream : colors.lineStrong }} />
        </Pressable>
      </View>

      <ScrollView horizontal showsHorizontalScrollIndicator={false} style={{ marginBottom: spacing.md, marginHorizontal: -spacing.lg }} contentContainerStyle={{ paddingHorizontal: spacing.lg }}>
        {filters.map((item) => (
          <Chip key={item.key} label={item.label} selected={filter === item.key} onPress={() => setFilter(item.key)} />
        ))}
      </ScrollView>

      {triageQuery.isPending ? <LoadingBlock label="Loading triage" /> : null}
      {triageQuery.isError ? <ErrorBlock message={(triageQuery.error as Error).message} onRetry={() => triageQuery.refetch()} /> : null}
      {data && data.patients.length === 0 ? (
        <EmptyState title="No patients in this view" message="Try another filter or clear 'My patients only'." />
      ) : null}

      {data?.patients.map((item) => (
        <TriageCard
          key={item.patient_id}
          item={item}
          onPress={() => navigation.navigate('PatientDetail', { patientId: item.patient_id, patientName: item.full_name || undefined })}
        />
      ))}
    </Screen>
  );
}

function Kpi({ label, value, tone, first }: { label: string; value: number; tone: string; first?: boolean }) {
  return (
    <View style={{ width: '33.33%', marginTop: first ? 0 : spacing.md }}>
      <AppText
        style={{
          fontFamily: fonts.semibold,
          fontSize: 30,
          lineHeight: 33,
          letterSpacing: -1.2,
          color: tone,
          fontVariant: ['tabular-nums'],
        }}
      >
        {value}
      </AppText>
      <AppText variant="micro" color="rgba(244,239,230,0.42)" style={{ marginTop: 2 }}>
        {label}
      </AppText>
    </View>
  );
}

function TriageCard({ item, onPress }: { item: TriageItem; onPress: () => void }) {
  const alert = item.has_emergency_alert;
  return (
    <Pressable onPress={onPress} style={({ pressed }) => ({ opacity: pressed ? 0.7 : 1 })}>
      <Card style={{ padding: 0, overflow: 'hidden' }}>
        <View style={{ flexDirection: 'row' }}>
          <View style={{ width: 4, backgroundColor: alert ? colors.primary : colors.lineStrong }} />
          <View style={{ flex: 1, padding: spacing.lg }}>
            <View style={{ flexDirection: 'row', alignItems: 'center' }}>
              <View
                style={{
                  width: 38,
                  height: 38,
                  borderRadius: 19,
                  backgroundColor: colors.surfaceSunken,
                  alignItems: 'center',
                  justifyContent: 'center',
                  marginRight: 12,
                }}
              >
                <AppText variant="bodyStrong" color={colors.inkSoft} style={{ fontSize: 12 }}>
                  {initials(item.full_name || 'PT')}
                </AppText>
              </View>
              <View style={{ flex: 1, paddingRight: spacing.sm }}>
                <AppText variant="h3" numberOfLines={1}>
                  {item.full_name || item.external_id || item.patient_id.slice(0, 8)}
                </AppText>
                <AppText variant="micro" color={colors.muted} style={{ marginTop: 2 }}>
                  {item.patient_id.slice(0, 12)} · Dr. {item.assigned_doctor_name || 'unassigned'}
                </AppText>
              </View>
              <BpCategoryBadge category={item.risk_category} />
            </View>

            <View style={{ flexDirection: 'row', marginTop: spacing.lg, alignItems: 'flex-end' }}>
              <Vital label="BP" value={item.latest_sbp !== null && item.latest_dbp !== null && item.latest_sbp !== undefined && item.latest_dbp !== undefined ? Math.round(item.latest_sbp) + '/' + Math.round(item.latest_dbp) : '--'} strong />
              <Vital label="MAP" value={item.latest_map !== undefined && item.latest_map !== null ? String(Math.round(item.latest_map)) : '--'} />
              <Vital label="HR" value={item.latest_hr !== undefined && item.latest_hr !== null ? String(Math.round(item.latest_hr)) : '--'} />
              <View style={{ flex: 1.4 }}>
                <AppText variant="micro" color={colors.muted}>
                  Last reading
                </AppText>
                <AppText variant="small" color={colors.inkSoft} style={{ marginTop: 3 }}>
                  {item.last_observation_time ? relativeTime(item.last_observation_time) : '--'}
                </AppText>
              </View>
              <Ionicons name="arrow-forward" size={16} color={colors.mutedLight} />
            </View>

            {item.alert_reasons.length > 0 ? (
              <View style={{ marginTop: spacing.md, backgroundColor: colors.dangerSoft, borderRadius: radius.md, paddingHorizontal: 10, paddingVertical: 8 }}>
                {item.alert_reasons.slice(0, 3).map((reason) => (
                  <AppText key={reason} variant="micro" color={colors.danger} style={{ marginTop: 2, lineHeight: 15 }}>
                    {'• ' + reason}
                  </AppText>
                ))}
              </View>
            ) : null}
          </View>
        </View>
      </Card>
    </Pressable>
  );
}

function Vital({ label, value, strong }: { label: string; value: string; strong?: boolean }) {
  return (
    <View style={{ flex: 1 }}>
      <AppText variant="micro" color={colors.muted}>
        {label}
      </AppText>
      <AppText
        variant={strong ? 'bodyStrong' : 'small'}
        style={{ marginTop: 2, fontVariant: ['tabular-nums'], fontSize: strong ? 16 : 14 }}
      >
        {value}
      </AppText>
    </View>
  );
}
