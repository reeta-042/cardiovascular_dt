import React, { useMemo, useState } from 'react';
import { Pressable, View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import { listHospitalPatients } from '../../api/hospitals';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import { AppText, Badge, Card, EmptyState, ErrorBlock, LoadingBlock, Screen, TextField } from '../../components/ui';
import { ScreenIntro } from '../../components/ScreenIntro';
import { initials, titleCase } from '../../lib/format';
import type { PatientsStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<PatientsStackParamList, 'HospitalPatients'>;

export function HospitalPatientsScreen({ navigation }: Props) {
  const activeHospitalId = useAuthStore((s) => s.activeHospitalId);
  const [search, setSearch] = useState('');
  const query = useQuery({
    queryKey: ['hospital-patients', activeHospitalId],
    queryFn: () => listHospitalPatients(activeHospitalId as string, 200),
    enabled: !!activeHospitalId,
  });

  const patients = useMemo(() => {
    const rows = query.data?.patients || [];
    const term = search.trim().toLowerCase();
    if (!term) return rows;
    return rows.filter((patient) =>
      [patient.full_name, patient.external_id, patient.patient_id]
        .filter(Boolean)
        .some((value) => String(value).toLowerCase().includes(term)),
    );
  }, [query.data, search]);

  const openPatient = (patientId: string, patientName?: string | null) => {
    const parent = navigation.getParent<any>();
    parent?.navigate('TriageTab', {
      screen: 'PatientDetail',
      params: { patientId, patientName: patientName || undefined },
    });
  };

  return (
    <Screen refreshing={query.isFetching} onRefresh={() => query.refetch()}>
      <ScreenIntro
        kicker="Directory"
        title="Patients"
        subtitle={query.data ? query.data.patients.length + ' records in this hospital workspace.' : 'Your hospital patient directory.'}
        action={
          <Pressable
            onPress={() => navigation.navigate('CreatePatient')}
            style={({ pressed }) => ({
              width: 44,
              height: 44,
              borderRadius: 22,
              backgroundColor: colors.ink,
              alignItems: 'center',
              justifyContent: 'center',
              opacity: pressed ? 0.75 : 1,
            })}
            accessibilityLabel="New patient"
          >
            <Ionicons name="add" size={22} color={colors.cream} />
          </Pressable>
        }
      />

      <TextField
        value={search}
        onChangeText={setSearch}
        placeholder="Search name, external ID or patient ID"
        containerStyle={{ marginBottom: spacing.md }}
      />

      {query.isPending ? <LoadingBlock label="Loading directory" /> : null}
      {query.isError ? <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} /> : null}
      {!activeHospitalId ? <EmptyState title="No hospital selected" message="Choose a hospital from the triage board first." /> : null}
      {query.data && patients.length === 0 ? (
        <EmptyState title="No patients found" message={search ? 'Try a different search.' : 'Onboard your first patient to get started.'} />
      ) : null}

      {patients.map((patient) => (
        <Pressable
          key={patient.patient_id}
          onPress={() => openPatient(patient.patient_id, patient.full_name)}
          style={({ pressed }) => ({ opacity: pressed ? 0.7 : 1 })}
        >
          <Card style={{ padding: spacing.lg }}>
            <View style={{ flexDirection: 'row', alignItems: 'center' }}>
              <View
                style={{
                  width: 42,
                  height: 42,
                  borderRadius: 21,
                  backgroundColor: colors.surfaceSunken,
                  alignItems: 'center',
                  justifyContent: 'center',
                  marginRight: 12,
                }}
              >
                <AppText variant="bodyStrong" color={colors.inkSoft} style={{ fontSize: 13 }}>
                  {initials(patient.full_name || 'PT')}
                </AppText>
              </View>
              <View style={{ flex: 1, paddingRight: spacing.sm }}>
                <AppText variant="h3" numberOfLines={1}>
                  {patient.full_name || patient.external_id || patient.patient_id.slice(0, 8)}
                </AppText>
                <AppText variant="micro" color={colors.muted} style={{ marginTop: 2 }}>
                  {patient.patient_id.slice(0, 12)} · {patient.sex || 'sex unknown'}
                </AppText>
              </View>
              <Badge
                label={titleCase(patient.consent_status)}
                tone={patient.consent_status === 'granted' ? 'success' : 'warn'}
                dot
              />
            </View>
            <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.md, paddingLeft: 54 }}>
              <View
                style={{
                  borderWidth: 1,
                  borderColor: colors.line,
                  borderRadius: radius.pill,
                  paddingHorizontal: 9,
                  paddingVertical: 3,
                }}
              >
                <AppText variant="micro" color={colors.muted}>
                  {patient.retention_policy}
                </AppText>
              </View>
              {patient.assigned_doctor_id ? <Badge label="Assigned" tone="primary" /> : <Badge label="Unassigned" tone="default" />}
            </View>
          </Card>
        </Pressable>
      ))}
    </Screen>
  );
}
