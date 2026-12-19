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

function packetBlob(file: PacketFile): Blob {
  return {
    uri: file.uri,
    name: file.name,
    type: file.type || 'application/octet-stream',
  } as unknown as Blob;
}

/** Uploads one finished binary capture as multipart form data. */
export function uploadPacket(file: PacketFile, meta: PacketUploadMeta): Promise<SensorUploadResult> {
  const form = new FormData();
  form.append('file', packetBlob(file));
  form.append('patient_id', meta.patientId);
  form.append('device_id', meta.deviceId);
  form.append('idempotency_key', meta.idempotencyKey);
  if (meta.sequence !== undefined) form.append('sequence', String(meta.sequence));
  const headers: Record<string, string> = {
    'Idempotency-Key': meta.idempotencyKey,
  };
  if (meta.offline) headers['X-Offline-Capture'] = '1';
  return request('/sensor/uploads', { method: 'POST', formData: form, headers, timeoutMs: 60000 });
}

/** Sends several queued captures together; the server reports each result. */
export function syncPacketFiles(files: PacketFile[]): Promise<BatchSyncResult> {
  const form = new FormData();
  files.forEach((file) => form.append('files', packetBlob(file)));
  return request('/sensor/uploads/sync', { method: 'POST', formData: form, timeoutMs: 120000 });
}

export function getUploadResult(uploadId: string): Promise<Record<string, unknown>> {
  return request('/sensor/uploads/' + uploadId + '/result');
}

export function getUploadReport(uploadId: string): Promise<UploadReportResult> {
  return request('/sensor/uploads/' + uploadId + '/report');
}
