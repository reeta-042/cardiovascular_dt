/**
 * CardioSynX wearable radio profile.
 *
 * Hardware exposes two GATT characteristics under the primary service:
 * 1. Stream (notify-only): pushes 212-byte BinaryPacket structs (25 samples each).
 * 2. Control (read/write): accepts start/stop commands and responds with "OK".
 *
 * TODO: Confirm the exact UUIDs, device name prefix, magic, version,
 * start/stop command bytes, and ADC scaling with the hardware team.
 */

export const BLE_SERVICE_UUID = '4fafc201-1fb5-459e-8fcc-c5c9c331914b';
export const BLE_CONTROL_UUID = '8ec90002-f315-4f60-9fb8-838830daea50';
export const BLE_STREAM_UUID = '8ec90003-f315-4f60-9fb8-838830daea50';
export const BLE_STATUS_UUID = '8ec90004-f315-4f60-9fb8-838830daea50';

export const BLE_NAME_PREFIX = 'CardioSynX';
export const BLE_MTU = 247;
export const BLE_SCAN_TIMEOUT_MS = 15000;
export const BLE_CONNECT_TIMEOUT_MS = 12000;

/** Hardware BinaryPacket layout (BUFFER_SIZE = 25 -> 212 bytes total). */
export const BINARY_PACKET_BUFFER_SIZE = 25;
export const BINARY_PACKET_HEADER_BYTES = 8; // uint16 magic + uint8 version + uint8 flag + uint32 packetNumber
export const BINARY_PACKET_SAMPLES_BYTES = BINARY_PACKET_BUFFER_SIZE * 4 * 2; // int32 ECG[25] + uint32 PPG[25]
export const BINARY_PACKET_TRAILER_BYTES = 4; // int16 HEARTRATE + int16 SPO2
export const BINARY_PACKET_TOTAL_BYTES =
  BINARY_PACKET_HEADER_BYTES + BINARY_PACKET_SAMPLES_BYTES + BINARY_PACKET_TRAILER_BYTES;
export const BINARY_PACKET_FLAG_CREDIBLE = 0;

/** Confirmed hardware BinaryPacket header & scaling. */
export const BINARY_PACKET_MAGIC: number | null = 0x4354;
export const BINARY_PACKET_VERSION: number | null = 1;
export const BINARY_PACKET_LITTLE_ENDIAN = true;

/** Divide 24-bit ECG (in int32) by 2^8 and 18-bit PPG (in uint32) by 2^2. */
export const BINARY_PACKET_ECG_DIVISOR = 256;
export const BINARY_PACKET_PPG_DIVISOR = 4;

/** Control characteristic commands (hardware responds "OK"). */
export const BINARY_CMD_START = 'START';
export const BINARY_CMD_STOP = 'STOP';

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
export const CAPTURE_TARGET_SAMPLES = DEFAULT_SAMPLE_RATE_HZ * CAPTURE_SECONDS; // 3,750 credible samples (150 packets)
export const CAPTURE_TIMEOUT_SECONDS = 35;
export const LIVE_WINDOW_SAMPLES = 500;
