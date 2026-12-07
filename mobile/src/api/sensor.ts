import { request } from './client';

export interface SensorUploadResult {
  upload_id: string;
  status?: string;
  duplicate?: boolean;
  [key: string]: unknown;
}

// BLE capture is intentionally stubbed until the native prebuild lands.
// When it does, ctb1 packets will be posted here as multipart .bin files.
export function uploadPacketStub(): Promise<SensorUploadResult> {
  return Promise.reject(
    new Error('BLE capture is not enabled in this Expo build. Use the wearable capture flow in the next milestone.'),
  );
}

export function syncUploadQueueStub(): Promise<{ results: unknown[]; count: number }> {
  return Promise.reject(new Error('Offline sync is enabled with the BLE milestone.'));
}

export function getUploadResult(uploadId: string): Promise<Record<string, unknown>> {
  return request('/sensor/uploads/' + uploadId + '/result');
}
