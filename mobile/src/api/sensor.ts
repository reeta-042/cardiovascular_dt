import { File } from 'expo-file-system';
import { request } from './client';

export interface SensorUploadResult {
  upload_id: string;
  patient_id?: string;
  device_id?: string | null;
  status?: string;
  duplicate?: boolean;
  packet_id?: string;
  packet_sha256?: string;
  sample_rate_hz?: number;
  ecg_count?: number;
  ppg_count?: number;
  quality?: number | null;
  [key: string]: unknown;
}

export interface PacketFile {
  uri: string;
  name: string;
  type?: string;
}

export interface PacketUploadMeta {
  patientId: string;
  deviceId: string;
  idempotencyKey: string;
  sequence?: number;
  offline?: boolean;
}

export interface UploadReportResult {
  upload_id: string;
  patient_id: string;
  packet_sha256?: string;
  capture_start_us?: number;
  status: 'waiting' | 'ready';
  observation_id?: string;
  mode?: 'sensor_only' | 'cardiosynx_prior_aware' | string;
  historical?: boolean;
  quality?: number | null;
  clinically_validated?: boolean;
  pressures?: { SBP: number; DBP: number; MAP?: number; PP?: number } | null;
  hr_bpm?: number | null;
  review_required?: boolean;
  notice?: string;
}

export interface BatchSyncResult {
  results: {
    filename?: string;
    status: string;
    duplicate?: boolean;
    upload?: SensorUploadResult;
    error?: { code?: string; message?: string; [key: string]: unknown };
  }[];
  count: number;
}

/** Uploads one finished binary capture as raw application/octet-stream bytes. */
export async function uploadPacket(file: PacketFile, meta: PacketUploadMeta): Promise<SensorUploadResult> {
  const bytes = await new File(file.uri).bytes();
  const headers: Record<string, string> = {
    'Content-Type': 'application/octet-stream',
    'X-Patient-Id': meta.patientId,
    'X-Device-Id': meta.deviceId,
    'Idempotency-Key': meta.idempotencyKey,
  };
  if (meta.offline) headers['X-Offline-Capture'] = '1';
  return request('/sensor/uploads', { method: 'POST', rawBody: bytes, headers, timeoutMs: 60000 });
}

/** Sends several queued captures together; the server reports each result. */
export function syncPacketFiles(files: PacketFile[]): Promise<BatchSyncResult> {
  const form = new FormData();
  files.forEach((file) => form.append('files', new File(file.uri) as unknown as Blob));
  return request('/sensor/uploads/sync', { method: 'POST', formData: form, timeoutMs: 120000 });
}

export function getUploadResult(uploadId: string): Promise<Record<string, unknown>> {
  return request('/sensor/uploads/' + uploadId + '/result');
}

export function getUploadReport(uploadId: string): Promise<UploadReportResult> {
  return request('/sensor/uploads/' + uploadId + '/report');
}
