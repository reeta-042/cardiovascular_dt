import React from 'react';
import { View } from 'react-native';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { colors, spacing } from '../../theme';
import { AppText, Button, Card, Screen } from '../../components/ui';
import type { PatientsStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<PatientsStackParamList, 'EhrIntakeForPatient'>;

export function EhrIntakeForPatientScreen({ navigation, route }: Props) {
  const { patientId, patientName } = route.params;
  return (
    <Screen>
      <Card>
        <AppText variant="h2">EHR intake</AppText>
        <AppText variant="small" color={colors.muted} style={{ marginTop: 4 }}>
          {patientName || patientId}
        </AppText>
        <AppText variant="small" color={colors.inkSoft} style={{ marginTop: spacing.md, lineHeight: 19 }}>
          Upload a clinic document for OCR, or enter vitals and labs manually. Either path creates a record; seed it
          as a prior to enable twin predictions.
        </AppText>
      </Card>
      <Button
        label="Upload document"
        onPress={() => navigation.navigate('EhrUpload', { patientId, patientName })}
        style={{ marginBottom: spacing.sm }}
      />
      <Button
        label="Enter vitals manually"
        variant="secondary"
        onPress={() => navigation.navigate('EhrManualEntry', { patientId, patientName })}
      />
    </Screen>
  );
}
