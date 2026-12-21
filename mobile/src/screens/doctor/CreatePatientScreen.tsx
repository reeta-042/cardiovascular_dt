import React, { useState } from 'react';
import { Alert, View } from 'react-native';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { createHospitalPatient, listMembers } from '../../api/hospitals';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, spacing } from '../../theme';
import { AppText, Button, Card, Chip, Screen, TextField } from '../../components/ui';
import type { PatientsStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<PatientsStackParamList, 'CreatePatient'>;

export function CreatePatientScreen({ navigation }: Props) {
  const activeHospitalId = useAuthStore((s) => s.activeHospitalId);
  const queryClient = useQueryClient();
  const [fullName, setFullName] = useState('');
  const [externalId, setExternalId] = useState('');
  const [dob, setDob] = useState('');
  const [sex, setSex] = useState<'female' | 'male' | 'other' | 'unknown'>('unknown');
  const [consent, setConsent] = useState<'unknown' | 'granted'>('unknown');
  const [retention, setRetention] = useState('derived_only');
  const [doctorId, setDoctorId] = useState('');
  const [error, setError] = useState<string | null>(null);

  const membersQuery = useQuery({
    queryKey: ['hospital-members', activeHospitalId],
    queryFn: () => listMembers(activeHospitalId as string),
    enabled: !!activeHospitalId,
  });
  const clinicians = (membersQuery.data || []).filter((m) => {
    const role = String(m.role || '').toLowerCase();
    return role === 'clinician' || role === 'hospital_admin';
  });

  const mutation = useMutation({
    mutationFn: () => {
      if (!activeHospitalId) throw new Error('No hospital selected.');
      return createHospitalPatient(activeHospitalId, {
        full_name: fullName.trim() || undefined,
        external_id: externalId.trim() || undefined,
        date_of_birth: dob.trim() || undefined,
        sex,
        consent_status: consent,
        retention_policy: retention,
        assigned_doctor_id: doctorId.trim() || undefined,
      });
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['hospital-patients', activeHospitalId] });
      void queryClient.invalidateQueries({ queryKey: ['triage', activeHospitalId] });
      Alert.alert('Patient created', 'The patient record is ready. Add a starting clinic record before running predictions.', [
        { text: 'OK', onPress: () => navigation.goBack() },
      ]);
    },
    onError: (err) => setError(err instanceof ApiError ? err.message : 'Could not create the patient.'),
  });

  return (
    <Screen>
      <Card>
        <TextField label="Full name" value={fullName} onChangeText={setFullName} placeholder="Jane Doe" />
        <TextField label="External ID" value={externalId} onChangeText={setExternalId} placeholder="MRN-00123" />
        <TextField label="Date of birth" value={dob} onChangeText={setDob} placeholder="YYYY-MM-DD" />
        <AppText variant="small" color={colors.inkSoft} style={{ marginBottom: 6 }}>
          Sex
        </AppText>
        <View style={{ flexDirection: 'row', flexWrap: 'wrap', marginBottom: spacing.sm }}>
          {(['female', 'male', 'other', 'unknown'] as const).map((value) => (
            <Chip key={value} label={value} selected={sex === value} onPress={() => setSex(value)} />
          ))}
        </View>
        <AppText variant="small" color={colors.inkSoft} style={{ marginBottom: 6 }}>
          Consent
        </AppText>
        <View style={{ flexDirection: 'row', marginBottom: spacing.sm }}>
          {(['unknown', 'granted'] as const).map((value) => (
            <Chip key={value} label={value} selected={consent === value} onPress={() => setConsent(value)} />
          ))}
        </View>
        <AppText variant="small" color={colors.inkSoft} style={{ marginBottom: 6 }}>
          Raw retention
        </AppText>
        <View style={{ flexDirection: 'row', flexWrap: 'wrap', marginBottom: spacing.sm }}>
          {['derived_only', 'raw_30d', 'raw_90d', 'raw_1y'].map((value) => (
            <Chip key={value} label={value} selected={retention === value} onPress={() => setRetention(value)} />
          ))}
        </View>
        <AppText variant="small" color={colors.inkSoft} style={{ marginBottom: 6 }}>
          Assign doctor (optional)
        </AppText>
        {clinicians.length > 0 ? (
          <View style={{ flexDirection: 'row', flexWrap: 'wrap', marginBottom: spacing.sm }}>
            {clinicians.map((member) => {
              const id = String(member.user_id || '');
              const name = String(member.full_name || member.email || id.slice(0, 8));
              return (
                <Chip
                  key={id}
                  label={name}
                  selected={doctorId === id}
                  onPress={() => setDoctorId(doctorId === id ? '' : id)}
                />
              );
            })}
          </View>
        ) : (
          <TextField label="Doctor user ID (optional)" value={doctorId} onChangeText={setDoctorId} placeholder="doctor user id" />
        )}
        {error ? (
          <AppText variant="small" color={colors.danger} style={{ marginBottom: spacing.sm }}>
            {error}
          </AppText>
        ) : null}
        <Button label="Create patient" onPress={() => mutation.mutate()} loading={mutation.isPending} />
      </Card>
    </Screen>
  );
}
