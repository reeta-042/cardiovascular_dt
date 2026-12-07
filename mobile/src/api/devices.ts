import { request } from './client';
import type { Device } from '../types/api';

export function listHospitalDevices(hospitalId: string): Promise<Device[]> {
  return request('/hospitals/' + hospitalId + '/devices');
}

export function registerDevice(
  hospitalId: string,
  body: { label?: string; model?: string; firmware?: string; patient_id?: string; metadata?: Record<string, unknown> },
): Promise<Device & { credential?: string }> {
  return request('/hospitals/' + hospitalId + '/devices', { method: 'POST', body });
}

export function listPatientDevices(patientId: string): Promise<Device[]> {
  return request('/patients/' + patientId + '/devices');
}

export function pairDevice(deviceId: string, patientId: string): Promise<Device> {
  return request('/devices/' + deviceId + '/pair', { method: 'POST', body: { patient_id: patientId } });
}

export function unpairDevice(deviceId: string): Promise<Device> {
  return request('/devices/' + deviceId + '/unpair', { method: 'POST' });
}

export function rotateDeviceCredential(deviceId: string): Promise<{ credential: string; [key: string]: unknown }> {
  return request('/devices/' + deviceId + '/rotate-credential', { method: 'POST' });
}

export function revokeDevice(deviceId: string): Promise<Record<string, unknown>> {
  return request('/devices/' + deviceId + '/revoke', { method: 'POST' });
}

export function getEdgeSnapshot(patientId: string): Promise<Record<string, unknown>> {
  return request('/patients/' + patientId + '/edge-snapshot');
}
