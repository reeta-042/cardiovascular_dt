/**
 * CardioSynX wearable radio profile, version 1.
 *
 * The wearable exposes one primary service with three characteristics:
 * a writable control channel, a notifying data channel, and a readable
 * status channel. Data notifications carry small frames; sample frames hold
 * pairs of 16-bit ECG/PPG values and packet frames hold slices of a finished
 * binary capture.
 */

export const BLE_SERVICE_UUID = '8ec90001-f315-4f60-9fb8-838830daea50';
export const BLE_CONTROL_UUID = '8ec90002-f315-4f60-9fb8-838830daea50';
export const BLE_STREAM_UUID = '8ec90003-f315-4f60-9fb8-838830daea50';
export const BLE_STATUS_UUID = '8ec90004-f315-4f60-9fb8-838830daea50';

export const BLE_NAME_PREFIX = 'CardioSynX';
export const BLE_MTU = 247;
export const BLE_SCAN_TIMEOUT_MS = 15000;
export const BLE_CONNECT_TIMEOUT_MS = 12000;

/** Every notification starts with 0xA5 0x5A, a type byte and a length byte. */
export const FRAME_SYNC_0 = 0xa5;
export const FRAME_SYNC_1 = 0x5a;
export const FRAME_HEADER_BYTES = 4;
/** Keep frames below the smallest useful negotiated BLE payload. */
export const MAX_FRAME_PAYLOAD = 236;

export const FrameType = {
  CAPTURE_SLICE: 0x01,
  SAMPLE_PAIRS: 0x02,
  STATUS: 0x03,
  DEVICE_ERROR: 0x04,
} as const;

export const Command = {
  START_SAMPLES: 0x01,
  START_CAPTURE: 0x02,
  STOP: 0x03,
  REQUEST_STATUS: 0x04,
  SET_SAMPLE_RATE: 0x05,
  IDENTIFY: 0x06,
} as const;

export const DEFAULT_SAMPLE_RATE_HZ = 125;
export const CAPTURE_SECONDS = 30;
export const CAPTURE_TIMEOUT_SECONDS = 35;
export const LIVE_WINDOW_SAMPLES = 500;
