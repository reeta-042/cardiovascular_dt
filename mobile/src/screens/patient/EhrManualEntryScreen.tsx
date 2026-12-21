import React, { useState } from 'react';
import { Alert, Switch, View } from 'react-native';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { createEhrPrior, createEhrRecord, predict } from '../../api/patients';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, spacing } from '../../theme';
import { AppText, Button, Card, Chip, Divider, Screen, TextField } from '../../components/ui';

interface Props {
  navigation: { goBack: () => void };
  route: { params?: { patientId?: string; patientName?: string } };
};

const numericKeys = [
  'height_cm', 'weight_kg', 'creatinine', 'total_chol', 'hdl', 'ldl',
  'triglycerides', 'glucose', 'hba1c', 'sodium', 'potassium', 'crp', 'spo2',
] as const;

const optionalLabels: Record<string, string> = {
  height_cm: 'Height (cm)',
  weight_kg: 'Weight (kg)',
  creatinine: 'Creatinine (mg/dL)',
  total_chol: 'Total cholesterol (mg/dL)',
  hdl: 'HDL (mg/dL)',
  ldl: 'LDL (mg/dL)',
  triglycerides: 'Triglycerides (mg/dL)',
  glucose: 'Glucose (mg/dL)',
  hba1c: 'HbA1c (%)',
  sodium: 'Sodium (mmol/L)',
  potassium: 'Potassium (mmol/L)',
  crp: 'CRP (mg/L)',
  spo2: 'SpO2 (%)',
};

export function EhrManualEntryScreen({ navigation, route }: Props) {
  const storePatientId = useAuthStore((s) => s.patientId);
  const patientId = route.params?.patientId || storePatientId;
  const patientName = route.params?.patientName;
  const queryClient = useQueryClient();

  const [sbp, setSbp] = useState('');
  const [dbp, setDbp] = useState('');
  const [heartRate, setHeartRate] = useState('');
  const [age, setAge] = useState('');
  const [sex, setSex] = useState<'M' | 'F'>('M');
  const [smoker, setSmoker] = useState(false);
  const [diabetes, setDiabetes] = useState(false);
  const [bpSource, setBpSource] = useState<'clinic_cuff' | 'home_cuff'>('clinic_cuff');
  const [visitDate, setVisitDate] = useState('');
  const [values, setValues] = useState<Record<string, string>>({});
  const [error, setError] = useState<string | null>(null);

  const mutation = useMutation({
    mutationFn: async () => {
      if (!patientId) throw new Error('No patient selected.');
      let measurementTimestamp = Math.floor(Date.now() / 1000);
      if (visitDate.trim()) {
        const parsedMs = Date.parse(visitDate.trim() + 'T12:00:00Z');
        if (!Number.isFinite(parsedMs)) {
          throw new Error('Visit date must be YYYY-MM-DD.');
        }
        measurementTimestamp = Math.floor(parsedMs / 1000);
      }
      const structured: Record<string, unknown> = {
        sbp: Number(sbp),
        dbp: Number(dbp),
        heart_rate: Number(heartRate),
        age: Number(age),
        sex,
      };
      numericKeys.forEach((key) => {
        const raw = values[key];
        if (raw && raw.trim() !== '') structured[key] = Number(raw);
      });
      const record = await createEhrRecord({
        patient_id: patientId,
        structured_static: structured,
        context: { smoker, diabetes, bp_source: bpSource },
        source: 'ehr_endpoint',
        measurement_timestamp: measurementTimestamp,
      });
      await createEhrPrior(patientId, record.record_id).catch(() => undefined);
      await predict(patientId, record.record_id).catch(() => undefined);
      return record;
    },
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ['analysis', patientId] }),
        queryClient.invalidateQueries({ queryKey: ['reports', patientId] }),
        queryClient.invalidateQueries({ queryKey: ['trends', patientId] }),
        queryClient.invalidateQueries({ queryKey: ['records', patientId] }),
        queryClient.invalidateQueries({ queryKey: ['dossier', patientId] }),
        queryClient.invalidateQueries({ queryKey: ['triage'] }),
      ]);
      Alert.alert('Reading saved', 'Your starting reading was saved and your digital twin was updated.', [
        { text: 'OK', onPress: () => navigation.goBack() },
      ]);
    },
    onError: (err) => {
      setError(err instanceof ApiError ? err.message : 'Could not save the reading. Check your connection.');
    },
  });

  const submit = () => {
    setError(null);
    const sbpNum = Number(sbp);
    const dbpNum = Number(dbp);
    const hrNum = Number(heartRate);
    const ageNum = Number(age);
    if (!sbp || !dbp || !heartRate || !age) {
      setError('SBP, DBP, heart rate and age are required.');
      return;
    }
    if (sbpNum < 60 || sbpNum > 260) return setError('SBP must be between 60 and 260 mmHg.');
    if (dbpNum < 30 || dbpNum > 180) return setError('DBP must be between 30 and 180 mmHg.');
    if (dbpNum >= sbpNum) return setError('DBP must be lower than SBP.');
    if (hrNum < 30 || hrNum > 220) return setError('Heart rate must be between 30 and 220 bpm.');
    if (ageNum < 0 || ageNum > 120) return setError('Age must be between 0 and 120.');
    mutation.mutate();
  };

  return (
    <Screen>
      {patientName ? (
        <Card tone="flat">
          <AppText variant="small" color={colors.muted}>
            Adding a reading for
          </AppText>
          <AppText variant="bodyStrong">{patientName}</AppText>
        </Card>
      ) : null}

      <Card>
        <AppText variant="h3">Required vitals</AppText>
        <AppText variant="small" color={colors.muted} style={{ marginTop: 4, marginBottom: spacing.md }}>
          These four values give your digital twin its starting point.
        </AppText>
        <View style={{ flexDirection: 'row', gap: spacing.sm }}>
          <TextField label="SBP (mmHg)" value={sbp} onChangeText={setSbp} keyboardType="number-pad" placeholder="120" containerStyle={{ flex: 1 }} />
          <TextField label="DBP (mmHg)" value={dbp} onChangeText={setDbp} keyboardType="number-pad" placeholder="80" containerStyle={{ flex: 1 }} />
        </View>
        <View style={{ flexDirection: 'row', gap: spacing.sm }}>
          <TextField label="Heart rate (bpm)" value={heartRate} onChangeText={setHeartRate} keyboardType="number-pad" placeholder="72" containerStyle={{ flex: 1 }} />
          <TextField label="Age (years)" value={age} onChangeText={setAge} keyboardType="number-pad" placeholder="54" containerStyle={{ flex: 1 }} />
        </View>
        <AppText variant="small" color={colors.inkSoft} style={{ marginBottom: 6 }}>
          Sex
        </AppText>
        <View style={{ flexDirection: 'row', marginBottom: spacing.md }}>
          <Chip label="Male" selected={sex === 'M'} onPress={() => setSex('M')} />
          <Chip label="Female" selected={sex === 'F'} onPress={() => setSex('F')} />
        </View>
      </Card>

      <Card>
        <AppText variant="h3">Context</AppText>
        <AppText variant="small" color={colors.inkSoft} style={{ marginTop: spacing.sm, marginBottom: 6 }}>
          BP source
        </AppText>
        <View style={{ flexDirection: 'row', marginBottom: spacing.sm }}>
          <Chip label="Clinic cuff" selected={bpSource === 'clinic_cuff'} onPress={() => setBpSource('clinic_cuff')} />
          <Chip label="Home cuff" selected={bpSource === 'home_cuff'} onPress={() => setBpSource('home_cuff')} />
        </View>
        <TextField
          label="Visit date (optional)"
          value={visitDate}
          onChangeText={setVisitDate}
          placeholder="YYYY-MM-DD (defaults to today)"
        />
        <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginTop: spacing.sm }}>
          <AppText variant="body">Current smoker</AppText>
          <Switch value={smoker} onValueChange={setSmoker} trackColor={{ true: colors.primary }} />
        </View>
        <Divider style={{ marginVertical: spacing.sm }} />
        <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
          <AppText variant="body">Diabetes</AppText>
          <Switch value={diabetes} onValueChange={setDiabetes} trackColor={{ true: colors.primary }} />
        </View>
      </Card>

      <Card>
        <AppText variant="h3">Optional labs & anthropometrics</AppText>
        <AppText variant="small" color={colors.muted} style={{ marginTop: 4, marginBottom: spacing.md }}>
          Adding height, weight, creatinine and lipids unlocks eGFR, BMI and ASCVD correlates in the clinician dossier.
        </AppText>
        <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm }}>
          {numericKeys.map((key) => (
            <TextField
              key={key}
              label={optionalLabels[key]}
              value={values[key] || ''}
              onChangeText={(text) => setValues((prev) => ({ ...prev, [key]: text }))}
              keyboardType="decimal-pad"
              containerStyle={{ width: '48%' }}
              placeholder="--"
            />
          ))}
        </View>
        {error ? (
          <AppText variant="small" color={colors.danger} style={{ marginBottom: spacing.sm }}>
            {error}
          </AppText>
        ) : null}
        <Button label="Save & update twin" onPress={submit} loading={mutation.isPending} />
      </Card>

      <Card tone="flat">
        <AppText variant="small" color={colors.muted} style={{ lineHeight: 19 }}>
          Manual values are saved as a clinic record, then used to update your twin. Readings are attributed to your
          account in the clinical audit trail.
        </AppText>
      </Card>
    </Screen>
  );
}
