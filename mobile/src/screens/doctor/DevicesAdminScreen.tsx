import React, { useCallback, useState } from 'react';
import { Alert, View } from 'react-native';
import { useFocusEffect } from '@react-navigation/native';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { BLE_SERVICE_UUID } from '../../ble/constants';
import { listHospitalPatients } from '../../api/hospitals';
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
import { AppText, Badge, Button, Card, Chip, EmptyState, ErrorBlock, KeyValue, LoadingBlock, Screen, SectionHeader, TextField } from '../../components/ui';
import { relativeTime } from '../../lib/format';
import type { ToolsStackParamList } from '../../navigation/types';

type Props = NativeStackScreenProps<ToolsStackParamList, 'DevicesAdmin'>;

export function DevicesAdminScreen(_props: Props) {
  const activeHospitalId = useAuthStore((s) => s.activeHospitalId);
  const queryClient = useQueryClient();
  const [deviceIdInput, setDeviceIdInput] = useState(BLE_SERVICE_UUID);
  const [label, setLabel] = useState('');
  const [model, setModel] = useState('ESP32-S3');
  const [firmware, setFirmware] = useState('');
  const [serial, setSerial] = useState('');
  const [selectedPatientId, setSelectedPatientId] = useState('');
  const [patientFilter, setPatientFilter] = useState('');

  const query = useQuery({
    queryKey: ['devices', activeHospitalId],
    queryFn: () => listHospitalDevices(activeHospitalId as string),
    enabled: !!activeHospitalId,
  });

  const patientsQuery = useQuery({
    queryKey: ['hospital-patients', activeHospitalId],
    queryFn: () => listHospitalPatients(activeHospitalId as string, 100),
    enabled: !!activeHospitalId,
  });

  const refetch = useCallback(
    (patientId?: string) => {
      void queryClient.invalidateQueries({ queryKey: ['devices', activeHospitalId] });
      void queryClient.invalidateQueries({ queryKey: ['hospital-patients', activeHospitalId] });
      if (patientId) void queryClient.invalidateQueries({ queryKey: ['patient-devices', patientId] });
    },
    [activeHospitalId, queryClient],
  );

  useFocusEffect(
    useCallback(() => {
      if (activeHospitalId) refetch();
    }, [activeHospitalId, refetch]),
  );

  const patients = patientsQuery.data?.patients || [];
  const filteredPatients = patientFilter.trim()
    ? patients.filter((p) => {
        const name = (p.full_name || p.patient_id).toLowerCase();
        return name.includes(patientFilter.trim().toLowerCase());
      })
    : patients;
  const selectedPatient = patients.find((p) => p.patient_id === selectedPatientId);

  const registerMutation = useMutation({
    mutationFn: () =>
      registerDevice(activeHospitalId as string, {
        device_id: deviceIdInput.trim() || undefined,
        label: label.trim() || undefined,
        model: model.trim() || undefined,
        firmware: firmware.trim() || undefined,
        patient_id: selectedPatientId.trim() || undefined,
        metadata: serial.trim() ? { serial: serial.trim() } : undefined,
      }),
    onSuccess: (device) => {
      refetch(selectedPatientId.trim() || undefined);
      const idLine = 'Device ID:\n' + device.device_id;
      if (device.credential) {
        Alert.alert('Device registered', idLine + '\n\nOne-time credential:\n' + device.credential);
      } else {
        Alert.alert('Device registered', idLine);
      }
    },
    onError: (err) => Alert.alert('Could not register', err instanceof ApiError ? err.message : 'Try again.'),
  });

  const pairMutation = useMutation({
    mutationFn: (deviceId: string) => {
      const target = selectedPatientId.trim();
      if (!target) throw new Error('Select a patient above before pairing.');
      return pairDevice(deviceId, target);
    },
    onSuccess: async () => {
      refetch(selectedPatientId.trim());
      Alert.alert('Paired', 'The device is now linked to ' + (selectedPatient?.full_name || 'the patient') + '.');
    },
    onError: (err) => Alert.alert('Could not pair', err instanceof Error ? err.message : 'Try again.'),
  });

  const rotateMutation = useMutation({
    mutationFn: (deviceId: string) => rotateDeviceCredential(deviceId),
    onSuccess: (data) => {
      refetch();
      Alert.alert('Credential rotated', 'New one-time credential:\n\n' + data.credential);
    },
    onError: (err) => Alert.alert('Could not rotate', err instanceof ApiError ? err.message : 'Try again.'),
  });

  const revokeMutation = useMutation({
    mutationFn: (deviceId: string) => revokeDevice(deviceId),
    onSuccess: async () => {
      refetch();
      Alert.alert('Device revoked', 'The wearable can no longer send readings.');
    },
    onError: (err) => Alert.alert('Could not revoke', err instanceof ApiError ? err.message : 'Try again.'),
  });

  const unpairMutation = useMutation({
    mutationFn: (deviceId: string) => unpairDevice(deviceId),
    onSuccess: async (_data, _deviceId) => {
      refetch();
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
        <TextField
          label="Device UUID (optional)"
          value={deviceIdInput}
          onChangeText={setDeviceIdInput}
          placeholder={BLE_SERVICE_UUID}
          helper="Leave as the wearable service UUID for single-kit demos, or clear to generate a new ID."
        />
        <TextField label="Label" value={label} onChangeText={setLabel} placeholder="CardioSynX Kit 01" />
        <View style={{ flexDirection: 'row', gap: spacing.sm }}>
          <TextField label="Model" value={model} onChangeText={setModel} containerStyle={{ flex: 1 }} />
          <TextField label="Firmware" value={firmware} onChangeText={setFirmware} placeholder="1.0.0" containerStyle={{ flex: 1 }} />
        </View>
        <TextField label="Serial (optional)" value={serial} onChangeText={setSerial} placeholder="Printed on the wearable" />
        <Button label="Register device" onPress={() => registerMutation.mutate()} loading={registerMutation.isPending} />
      </Card>

      <Card>
        <AppText variant="h3">Select patient for pairing</AppText>
        <AppText variant="small" color={colors.muted} style={{ marginTop: 4, marginBottom: spacing.sm }}>
          {selectedPatient
            ? 'Selected: ' + (selectedPatient.full_name || selectedPatient.patient_id)
            : 'Tap a patient below, then tap Pair kit on any device.'}
        </AppText>
        <TextField
          label="Filter patients"
          value={patientFilter}
          onChangeText={setPatientFilter}
          placeholder="Search by name or ID"
        />
        {patientsQuery.isPending ? <LoadingBlock label="Loading clinic patients..." /> : null}
        {patientsQuery.isError ? <ErrorBlock message={(patientsQuery.error as Error).message} onRetry={() => patientsQuery.refetch()} /> : null}
        <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: spacing.xs }}>
          {filteredPatients.slice(0, 12).map((p) => (
            <Chip
              key={p.patient_id}
              label={p.full_name || p.patient_id.slice(0, 8)}
              selected={selectedPatientId === p.patient_id}
              onPress={() => setSelectedPatientId(selectedPatientId === p.patient_id ? '' : p.patient_id)}
            />
          ))}
        </View>
      </Card>

      <SectionHeader title="Hospital devices" />
      {query.isPending ? <LoadingBlock /> : null}
      {query.isError ? <ErrorBlock message={(query.error as Error).message} onRetry={() => query.refetch()} /> : null}
      {query.data && query.data.length === 0 ? (
        <EmptyState title="No devices" message="Register a wearable to begin provisioning." />
      ) : null}
      {query.data?.map((device) => {
        const pairedPatient = device.patient_id ? patients.find((p) => p.patient_id === device.patient_id) : null;
        return (
        <Card key={device.device_id}>
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
            <AppText variant="h3">{device.label || device.model || 'Wearable'}</AppText>
            <Badge label={device.status} tone={device.status === 'active' ? 'success' : device.status === 'maintenance' ? 'warn' : 'default'} dot />
          </View>
          <AppText variant="tiny" color={colors.muted} style={{ marginTop: 3 }}>
            ID {device.device_id}
          </AppText>
          <View style={{ marginTop: spacing.sm }}>
            <KeyValue
              label="Patient"
              value={
                pairedPatient
                  ? pairedPatient.full_name || pairedPatient.patient_id.slice(0, 12) + '...'
                  : device.patient_id
                    ? device.patient_id.slice(0, 12) + '...'
                    : 'unpaired'
              }
            />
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
        );
      })}
    </Screen>
  );
}
