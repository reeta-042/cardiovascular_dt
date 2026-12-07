import React, { useMemo, useState } from 'react';
import { Pressable, View } from 'react-native';
import { useQuery } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { listHospitalPatients } from '../../api/hospitals';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import { AppText, Badge, Button, Card, EmptyState, ErrorBlock, LoadingBlock, Screen, TextField } from '../../components/ui';
import { titleCase } from '../../lib/format';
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
      <View style={{ flexDirection: 'row', gap: spacing.sm, marginBottom: spacing.md }}>
        <TextField
          value={search}
          onChangeText={setSearch}
          placeholder="Search name, external ID or UUID"
          containerStyle={{ flex: 1, marginBottom: 0 }}
        />
        <Button label="New" onPress={() => navigation.navigate('CreatePatient')} fullWidth={false} style={{ width: 76, height: 48 }} />
      </View>

      {query.isPending ? <LoadingBlock /> : null}
      {query.isError ? <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} /> : null}
      {!activeHospitalId ? <EmptyState title="No hospital selected" message="Choose a hospital from the triage board first." /> : null}
      {query.data && patients.length === 0 ? (
        <EmptyState title="No patients found" message={search ? 'Try a different search.' : 'Onboard your first patient to get started.'} />
      ) : null}

      {patients.map((patient) => (
        <Pressable key={patient.patient_id} onPress={() => openPatient(patient.patient_id, patient.full_name)}>
          <Card>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <View style={{ flex: 1, paddingRight: spacing.sm }}>
                <AppText variant="h3">{patient.full_name || patient.external_id || patient.patient_id.slice(0, 8)}</AppText>
                <AppText variant="tiny" color={colors.muted} style={{ marginTop: 2 }}>
                  {patient.patient_id.slice(0, 12)}... | {patient.sex || 'sex unknown'}
                </AppText>
              </View>
              <Badge
                label={titleCase(patient.consent_status)}
                tone={patient.consent_status === 'granted' ? 'success' : 'warn'}
                dot
              />
            </View>
            <View style={{ flexDirection: 'row', gap: spacing.sm, marginTop: spacing.sm }}>
              <Badge label={patient.retention_policy} tone="default" />
              {patient.assigned_doctor_id ? <Badge label="Assigned" tone="primary" /> : <Badge label="Unassigned" tone="default" />}
            </View>
          </Card>
        </Pressable>
      ))}
    </Screen>
  );
}
