import React, { useState } from 'react';
import { Alert, View } from 'react-native';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import {
  listHospitalDevices,
  pairDevice,
  registerDevice,
  revokeDevice,
  rotateDeviceCredential,
  unpairDevice,
} from '../../api/devices';
import { ApiError } from '../../api/client';
import { useAuthStore } from '../../store/authStore';
import { colors, spacing } from '../../theme';
import { AppText, Badge, Button, Card, EmptyState, ErrorBlock, KeyValue, LoadingBlock, Screen, SectionHeader, TextField } from '../../components/ui';
import { relativeTime } from '../../lib/format';
import type { ToolsStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<ToolsStackParamList, 'DevicesAdmin'>;

export function DevicesAdminScreen(_props: Props) {
  const activeHospitalId = useAuthStore((s) => s.activeHospitalId);
  const queryClient = useQueryClient();
  const [label, setLabel] = useState('');
  const [model, setModel] = useState('ESP32-S3');
  const [firmware, setFirmware] = useState('');
  const [serial, setSerial] = useState('');
  const [patientId, setPatientId] = useState('');
  const [pairPatientId, setPairPatientId] = useState('');

  const query = useQuery({
    queryKey: ['devices', activeHospitalId],
    queryFn: () => listHospitalDevices(activeHospitalId as string),
    enabled: !!activeHospitalId,
  });

  const refetch = () => queryClient.invalidateQueries({ queryKey: ['devices', activeHospitalId] });

  const registerMutation = useMutation({
    mutationFn: () =>
      registerDevice(activeHospitalId as string, {
        label: label.trim() || undefined,
        model: model.trim() || undefined,
        firmware: firmware.trim() || undefined,
        patient_id: patientId.trim() || undefined,
        metadata: serial.trim() ? { serial: serial.trim() } : undefined,
      }),
    onSuccess: (device) => {
      void refetch();
      if (device.credential) {
        Alert.alert('Device registered', 'One-time credential (store or flash now):\n\n' + device.credential);
      } else {
        Alert.alert('Device registered', 'The device is ready to pair.');
      }
    },
    onError: (err) => Alert.alert('Could not register', err instanceof ApiError ? err.message : 'Try again.'),
  });

  const pairMutation = useMutation({
    mutationFn: (deviceId: string) => {
      const target = pairPatientId.trim() || patientId.trim();
      if (!target) throw new Error('Enter a patient ID to pair.');
      return pairDevice(deviceId, target);
    },
    onSuccess: async () => {
      await refetch();
      Alert.alert('Paired', 'The device is now linked to the patient.');
    },
    onError: (err) => Alert.alert('Could not pair', err instanceof Error ? err.message : 'Try again.'),
  });

  const rotateMutation = useMutation({
    mutationFn: (deviceId: string) => rotateDeviceCredential(deviceId),
    onSuccess: (data) => {
      void refetch();
      Alert.alert('Credential rotated', 'New one-time credential:\n\n' + data.credential);
    },
    onError: (err) => Alert.alert('Could not rotate', err instanceof ApiError ? err.message : 'Try again.'),
  });

  const revokeMutation = useMutation({
    mutationFn: (deviceId: string) => revokeDevice(deviceId),
    onSuccess: async () => {
      await refetch();
      Alert.alert('Device revoked', 'The wearable can no longer send readings.');
    },
    onError: (err) => Alert.alert('Could not revoke', err instanceof ApiError ? err.message : 'Try again.'),
  });

  const unpairMutation = useMutation({
    mutationFn: (deviceId: string) => unpairDevice(deviceId),
    onSuccess: async () => {
      await refetch();
      Alert.alert('Unpaired', 'The device was unpaired from the patient.');
    },
    onError: (err) => Alert.alert('Could not unpair', err instanceof ApiError ? err.message : 'Try again.'),
  });

  return (
    <Screen refreshing={query.isFetching} onRefresh={() => query.refetch()}>
      <Card>
        <AppText variant="h3">Register a wearable</AppText>
        <AppText variant="small" color={colors.muted} style={{ marginTop: 4, marginBottom: spacing.md }}>
          Registering returns a device ID and a one-time credential. Flash both onto the wearable, then pair it to a
          patient. The phone uses the ID to match the wearable to the right record.
        </AppText>
        <TextField label="Label" value={label} onChangeText={setLabel} placeholder="Ward A - Bed 3" />
        <View style={{ flexDirection: 'row', gap: spacing.sm }}>
          <TextField label="Model" value={model} onChangeText={setModel} containerStyle={{ flex: 1 }} />
          <TextField label="Firmware" value={firmware} onChangeText={setFirmware} placeholder="1.0.0" containerStyle={{ flex: 1 }} />
        </View>
        <TextField label="Serial (optional)" value={serial} onChangeText={setSerial} placeholder="Printed on the wearable" />
        <TextField label="Patient ID (optional)" value={patientId} onChangeText={setPatientId} placeholder="patient ID" />
        <Button label="Register device" onPress={() => registerMutation.mutate()} loading={registerMutation.isPending} />
      </Card>

      <TextField
        label="Pair to patient ID"
        value={pairPatientId}
        onChangeText={setPairPatientId}
        placeholder="Used by the Pair buttons below"
        helper="Leave blank to use the patient ID from registration."
      />

      <SectionHeader title="Hospital devices" />
      {query.isPending ? <LoadingBlock /> : null}
      {query.isError ? <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} /> : null}
      {query.data && query.data.length === 0 ? (
        <EmptyState title="No devices" message="Register a wearable to begin provisioning." />
      ) : null}
      {query.data?.map((device) => (
        <Card key={device.device_id}>
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
            <AppText variant="h3">{device.label || device.model || 'Wearable'}</AppText>
            <Badge label={device.status} tone={device.status === 'active' ? 'success' : device.status === 'maintenance' ? 'warn' : 'default'} dot />
          </View>
          <AppText variant="tiny" color={colors.muted} style={{ marginTop: 3 }}>
            ID {device.device_id}
          </AppText>
          <View style={{ marginTop: spacing.sm }}>
            <KeyValue label="Patient" value={device.patient_id ? device.patient_id.slice(0, 12) + '...' : 'unpaired'} />
            <KeyValue label="Firmware" value={device.firmware || '--'} />
            <KeyValue label="Serial" value={String(device.metadata?.serial || '--')} />
            <KeyValue label="Last seen" value={relativeTime(device.last_seen_at)} />
          </View>
          <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm, marginTop: spacing.md }}>
            <Button label="Pair kit" size="sm" variant="secondary" onPress={() => pairMutation.mutate(device.device_id)} loading={pairMutation.isPending && pairMutation.variables === device.device_id} fullWidth={false} style={{ flex: 1 }} />
            <Button label="Unpair kit" size="sm" variant="secondary" onPress={() => unpairMutation.mutate(device.device_id)} fullWidth={false} style={{ flex: 1 }} />
            <Button label="Rotate key" size="sm" variant="secondary" onPress={() => rotateMutation.mutate(device.device_id)} fullWidth={false} style={{ flex: 1 }} />
            <Button label="Revoke" size="sm" variant="danger" onPress={() => revokeMutation.mutate(device.device_id)} fullWidth={false} style={{ flex: 1 }} />
          </View>
        </Card>
      ))}
    </Screen>
  );
}
