import React, { useState } from 'react';
import { Alert, View } from 'react-native';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import * as DocumentPicker from 'expo-document-picker';
import { createEhrPrior, predict, uploadEhrDocument } from '../../api/patients';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, radius, spacing } from '../../theme';
import { AppText, Badge, Button, Card, KeyValue, Screen } from '../../components/ui';

interface Props {
  navigation: { goBack: () => void };
  route: { params?: { patientId?: string; patientName?: string } };
};

const MAX_MB = 20;

export function EhrUploadScreen({ navigation, route }: Props) {
  const storePatientId = useAuthStore((s) => s.patientId);
  const patientId = route.params?.patientId || storePatientId;
  const patientName = route.params?.patientName;
  const queryClient = useQueryClient();
  const [picked, setPicked] = useState<{ uri: string; name: string; type: string; size?: number } | null>(null);
  const [record, setRecord] = useState<any>(null);

  const pick = async () => {
    const result = await DocumentPicker.getDocumentAsync({
      type: ['application/pdf', 'image/png', 'image/jpeg', 'image/tiff', 'image/webp'],
      copyToCacheDirectory: true,
      multiple: false,
    });
    if (result.canceled || !result.assets || result.assets.length === 0) return;
    const asset = result.assets[0];
    if (asset.size && asset.size > MAX_MB * 1024 * 1024) {
      Alert.alert('File too large', 'Choose a document under ' + MAX_MB + ' MB.');
      return;
    }
    setPicked({
      uri: asset.uri,
      name: asset.name || 'record.pdf',
      type: asset.mimeType || 'application/pdf',
      size: asset.size,
    });
    setRecord(null);
  };

  const uploadMutation = useMutation({
    mutationFn: () => {
      if (!picked || !patientId) throw new Error('Choose a document first.');
      return uploadEhrDocument(patientId, { uri: picked.uri, name: picked.name, type: picked.type });
    },
    onSuccess: (data) => {
      setRecord(data);
      void queryClient.invalidateQueries({ queryKey: ['records', patientId] });
    },
    onError: (error) => {
      Alert.alert('Upload failed', error instanceof ApiError ? error.message : 'Could not upload the document.');
    },
  });

  const seedMutation = useMutation({
    mutationFn: async () => {
      if (!record || !patientId) throw new Error('No record to seed.');
      await createEhrPrior(patientId, record.record_id);
      await predict(patientId, record.record_id);
    },
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ['analysis', patientId] }),
        queryClient.invalidateQueries({ queryKey: ['reports', patientId] }),
        queryClient.invalidateQueries({ queryKey: ['trends', patientId] }),
      ]);
      Alert.alert('Twin updated', 'OCR extraction was seeded as a prior and the twin was re-estimated.', [
        { text: 'OK', onPress: () => navigation.goBack() },
      ]);
    },
    onError: (error) => {
      Alert.alert('Could not seed the twin', error instanceof Error ? error.message : 'Try again.');
    },
  });

  const staticData = (record && record.structured_static) || {};

  return (
    <Screen>
      {patientName ? (
        <Card tone="flat">
          <AppText variant="small" color={colors.muted}>
            Uploading for
          </AppText>
          <AppText variant="bodyStrong">{patientName}</AppText>
        </Card>
      ) : null}

      <Card>
        <AppText variant="h3">Upload a clinic document</AppText>
        <AppText variant="small" color={colors.muted} style={{ marginTop: 4, lineHeight: 19 }}>
          PDF, PNG, JPEG, TIFF or WebP up to {MAX_MB} MB. The server extracts labs and vitals with its OCR pipeline.
        </AppText>
        <Button label={picked ? 'Choose a different file' : 'Choose document'} variant="secondary" onPress={pick} style={{ marginTop: spacing.md }} />
        {picked ? (
          <View style={{ marginTop: spacing.sm }}>
            <AppText variant="bodyStrong" numberOfLines={1}>
              {picked.name}
            </AppText>
            <AppText variant="tiny" color={colors.muted}>
              {picked.type} {picked.size ? '| ' + (picked.size / 1024).toFixed(0) + ' KB' : ''}
            </AppText>
          </View>
        ) : null}
        <Button
          label="Upload & extract"
          onPress={() => uploadMutation.mutate()}
          disabled={!picked}
          loading={uploadMutation.isPending}
          style={{ marginTop: spacing.md }}
        />
      </Card>

      {record ? (
        <Card tone="accent">
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
            <AppText variant="h3" color={colors.accent}>
              Extraction complete
            </AppText>
            <Badge label="OCR" tone="success" dot />
          </View>
          <View style={{ marginTop: spacing.sm }}>
            <KeyValue label="Record" value={String(record.record_id || '--').slice(0, 8)} />
            <KeyValue label="SBP" value={staticData.sbp !== undefined ? String(staticData.sbp) + ' mmHg' : '--'} />
            <KeyValue label="DBP" value={staticData.dbp !== undefined ? String(staticData.dbp) + ' mmHg' : '--'} />
            <KeyValue label="Heart rate" value={staticData.heart_rate !== undefined ? String(staticData.heart_rate) + ' bpm' : '--'} />
            <KeyValue
              label="Quality"
              value={record.quality && typeof record.quality.record_quality === 'number' ? Math.round(record.quality.record_quality * 100) + '%' : '--'}
            />
          </View>
          {(record.quality?.missing_fields || []).length > 0 ? (
            <AppText variant="tiny" color={colors.warn} style={{ marginTop: 6 }}>
              Missing fields: {record.quality.missing_fields.join(', ')}
            </AppText>
          ) : null}
          <Button label="Seed twin & re-estimate" onPress={() => seedMutation.mutate()} loading={seedMutation.isPending} style={{ marginTop: spacing.md }} />
        </Card>
      ) : null}

      <Card tone="flat">
        <AppText variant="small" color={colors.muted} style={{ lineHeight: 19 }}>
          Documents are processed server-side. Raw files follow your retention policy; derived values feed the twin
          prior. Conflicts between OCR values are surfaced for clinician review.
        </AppText>
      </Card>
    </Screen>
  );
}
