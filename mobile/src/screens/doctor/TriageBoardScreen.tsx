import React, { useState } from 'react';
import { Pressable, View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { getTriage, listHospitals } from '../../api/hospitals';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import type { TriageItem } from '../../types/api';
import { AppText, Badge, Card, Chip, EmptyState, ErrorBlock, LoadingBlock, Screen, SegmentedControl } from '../../components/ui';
import { BpCategoryBadge } from '../../components/BpCategoryBadge';
import { relativeTime } from '../../lib/format';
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
  const user = useAuthStore((s) => s.user);
  const activeHospitalId = useAuthStore((s) => s.activeHospitalId);
  const setActiveHospital = useAuthStore((s) => s.setActiveHospital);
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

  return (
    <Screen refreshing={triageQuery.isFetching} onRefresh={() => triageQuery.refetch()}>
      {hospitals.length > 1 ? (
        <View style={{ flexDirection: 'row', flexWrap: 'wrap', marginBottom: spacing.sm }}>
          {hospitals.map((hospital) => (
            <Chip
              key={hospital.hospital_id}
              label={hospital.name}
              selected={hospital.hospital_id === hospitalId}
              onPress={() => setActiveHospital(hospital.hospital_id)}
            />
          ))}
        </View>
      ) : null}

      {!hospitalId && hospitalsQuery.isPending ? <LoadingBlock label="Loading hospital..." /> : null}
      {!hospitalId && !hospitalsQuery.isPending ? (
        <EmptyState title="No hospital workspace" message="Join or create a hospital to view the triage board." />
      ) : null}

      {data ? (
        <View style={{ flexDirection: 'row', flexWrap: 'wrap', marginBottom: spacing.sm }}>
          <Kpi label="Alerts" value={data.emergency_alert_count} tone={colors.danger} />
          <Kpi label="Crisis" value={data.crisis_count} tone={colors.danger} />
          <Kpi label="Stage 2" value={data.stage_2_count} tone={colors.warn} />
          <Kpi label="Stage 1" value={data.stage_1_count} tone={colors.warn} />
          <Kpi label="Elevated" value={data.elevated_count} tone={colors.accent} />
          <Kpi label="Normal" value={data.normal_count} tone={colors.success} />
        </View>
      ) : null}

      <Card tone="flat" style={{ paddingVertical: spacing.md }}>
        <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
          <AppText variant="bodyStrong">My patients only</AppText>
          <Pressable
            onPress={() => setMineOnly((value) => !value)}
            style={{
              backgroundColor: mineOnly ? colors.primary : colors.line,
              borderRadius: radius.pill,
              paddingHorizontal: 12,
              paddingVertical: 5,
            }}
          >
            <AppText variant="tiny" color={mineOnly ? colors.white : colors.inkSoft}>
              {mineOnly ? 'ON' : 'OFF'}
            </AppText>
          </Pressable>
        </View>
      </Card>

      <View style={{ flexDirection: 'row', flexWrap: 'wrap', marginTop: spacing.sm }}>
        {filters.map((item) => (
          <Chip key={item.key} label={item.label} selected={filter === item.key} onPress={() => setFilter(item.key)} />
        ))}
      </View>

      {triageQuery.isPending ? <LoadingBlock label="Loading triage..." /> : null}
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

function Kpi({ label, value, tone }: { label: string; value: number; tone: string }) {
  return (
    <View
      style={{
        backgroundColor: colors.surface,
        borderWidth: 1,
        borderColor: colors.line,
        borderRadius: radius.md,
        paddingHorizontal: spacing.md,
        paddingVertical: spacing.sm,
        marginRight: spacing.sm,
        marginBottom: spacing.sm,
        minWidth: 74,
      }}
    >
      <AppText variant="title" color={tone} style={{ fontSize: 22 }}>
        {value}
      </AppText>
      <AppText variant="tiny" color={colors.muted}>
        {label}
      </AppText>
    </View>
  );
}

function TriageCard({ item, onPress }: { item: TriageItem; onPress: () => void }) {
  return (
    <Pressable onPress={onPress}>
      <Card style={item.has_emergency_alert ? { borderLeftWidth: 5, borderLeftColor: colors.danger } : undefined}>
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'flex-start' }}>
          <View style={{ flex: 1, paddingRight: spacing.sm }}>
            <AppText variant="h3">{item.full_name || item.external_id || item.patient_id.slice(0, 8)}</AppText>
            <AppText variant="tiny" color={colors.muted} style={{ marginTop: 2 }}>
              {item.patient_id.slice(0, 12)}... | Dr. {item.assigned_doctor_name || 'unassigned'}
            </AppText>
          </View>
          <BpCategoryBadge category={item.risk_category} />
        </View>

        <View style={{ flexDirection: 'row', marginTop: spacing.md, gap: spacing.lg }}>
          <Vital label="BP" value={item.latest_sbp !== null && item.latest_dbp !== null && item.latest_sbp !== undefined && item.latest_dbp !== undefined ? Math.round(item.latest_sbp) + '/' + Math.round(item.latest_dbp) : '--'} />
          <Vital label="MAP" value={item.latest_map !== undefined && item.latest_map !== null ? String(Math.round(item.latest_map)) : '--'} />
          <Vital label="HR" value={item.latest_hr !== undefined && item.latest_hr !== null ? String(Math.round(item.latest_hr)) : '--'} />
          <Vital label="Last reading" value={item.last_observation_time ? relativeTime(item.last_observation_time) : '--'} />
        </View>

        {item.alert_reasons.length > 0 ? (
          <View style={{ marginTop: spacing.sm }}>
            {item.alert_reasons.slice(0, 3).map((reason) => (
              <AppText key={reason} variant="tiny" color={colors.danger} style={{ marginTop: 2 }}>
                {'\u2022 ' + reason}
              </AppText>
            ))}
          </View>
        ) : null}
      </Card>
    </Pressable>
  );
}

function Vital({ label, value }: { label: string; value: string }) {
  return (
    <View>
      <AppText variant="tiny" color={colors.muted}>
        {label}
      </AppText>
      <AppText variant="bodyStrong" style={{ marginTop: 1 }}>
        {value}
      </AppText>
    </View>
  );
}
