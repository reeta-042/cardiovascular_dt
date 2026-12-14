import { randomUUID } from 'expo-crypto';
import { sha256 } from 'js-sha256';
import { crc32 } from './crc32';

export const CTB1_MAGIC = 'CTB1';
export const CTB1_VERSION = 1;
export const CTB1_HEADER_BYTES = 128;
export const CTB1_TRAILER_BYTES = 32;
const MAX_PACKET_BYTES = 64 * 1024 * 1024;

const FLAG_ECG = 1;
const FLAG_PPG = 1 << 1;
const FLAG_RAW = 1 << 2;

export type SampleArray = ArrayLike<number>;

export interface EncodeCaptureOptions {
  ecg: SampleArray;
  ppg: SampleArray;
  patientId: string;
  deviceId: string;
  captureStartUs: number;
  sampleRateHz: number;
  packetId?: string;
  ecgScale?: number;
  ecgOffset?: number;
  ppgScale?: number;
  ppgOffset?: number;
  ecgUnit?: number;
  ppgUnit?: number;
  adcBits?: number;
  requestRawRetention?: boolean;
}

export interface EncodedCapture {
  bytes: Uint8Array;
  packetId: string;
  sha256: string;
  crc32: number;
  ecgCount: number;
  ppgCount: number;
  sampleRateHz: number;
  captureStartUs: number;
}

export interface CaptureHeader {
  packetId: string;
  patientId: string;
  deviceId: string;
  captureStartUs: number;
  sampleRateHz: number;
  layout: number;
  ecgCount: number;
  ppgCount: number;
  payloadLength: number;
  ecgScale: number;
  ecgOffset: number;
  ppgScale: number;
  ppgOffset: number;
  ecgEncoding: number;
  ppgEncoding: number;
  ecgUnit: number;
  ppgUnit: number;
  adcBits: number;
  flags: number;
  sha256: string;
  crc32: number;
}

function uuidBytes(value: string, label: string): Uint8Array {
  const hex = value.replace(/-/g, '').trim();
  if (!/^[0-9a-fA-F]{32}$/.test(hex)) {
    throw new Error(label + ' must be a UUID.');
  }
  const out = new Uint8Array(16);
  for (let i = 0; i < 16; i += 1) out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return out;
}

function uuidText(bytes: Uint8Array, start: number): string {
  const hex = Array.from(bytes.slice(start, start + 16), (value) => value.toString(16).padStart(2, '0')).join('');
  return hex.slice(0, 8) + '-' + hex.slice(8, 12) + '-' + hex.slice(12, 16) + '-' + hex.slice(16, 20) + '-' + hex.slice(20);
}

function toInt16(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(-32768, Math.min(32767, Math.round(value)));
}

function writeAscii(view: DataView, offset: number, text: string) {
  for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
}

function writeU64(view: DataView, offset: number, value: number) {
  const low = value % 0x100000000;
  const high = Math.floor(value / 0x100000000);
  view.setUint32(offset, low >>> 0, true);
  view.setUint32(offset + 4, high >>> 0, true);
}

function readU64(view: DataView, offset: number): number {
  const low = view.getUint32(offset, true);
  const high = view.getUint32(offset + 4, true);
  return high * 0x100000000 + low;
}

function hasherOf(bytes: Uint8Array): Uint8Array {
  return Uint8Array.from(sha256.array(bytes));
}

/**
 * Packs ECG and PPG samples into the backend's canonical CTB1 v1 packet:
 * 128-byte header, little-endian int16 payload, payload CRC-32, then a
 * SHA-256 trailer over header and payload.
 */
export function encodeCapture(options: EncodeCaptureOptions): EncodedCapture {
  const ecgCount = options.ecg.length;
  const ppgCount = options.ppg.length;
  if (ecgCount < 1 || ppgCount < 1) throw new Error('Both ECG and PPG samples are required.');
  if (ecgCount !== ppgCount) throw new Error('ECG and PPG must contain the same number of samples.');
  if (!Number.isFinite(options.sampleRateHz) || options.sampleRateHz < 1 || options.sampleRateHz > 4000) {
    throw new Error('Sample rate is outside the supported range.');
  }
  if (!Number.isFinite(options.captureStartUs) || options.captureStartUs <= 0) {
    throw new Error('Capture start time is invalid.');
  }

  const payloadLength = ecgCount * 2 + ppgCount * 2;
  const total = CTB1_HEADER_BYTES + payloadLength + CTB1_TRAILER_BYTES;
  if (total > MAX_PACKET_BYTES) throw new Error('Capture is too large to upload.');

  const bytes = new Uint8Array(total);
  const view = new DataView(bytes.buffer);
  writeAscii(view, 0, CTB1_MAGIC);
  view.setUint16(4, CTB1_VERSION, true);
  view.setUint16(6, CTB1_HEADER_BYTES, true);
  view.setUint32(8, FLAG_ECG | FLAG_PPG | (options.requestRawRetention ? FLAG_RAW : 0), true);
  bytes.set(uuidBytes(options.packetId || randomUUID(), 'Packet id'), 12);
  bytes.set(uuidBytes(options.patientId, 'Patient id'), 28);
  bytes.set(uuidBytes(options.deviceId, 'Device id'), 44);
  writeU64(view, 60, Math.round(options.captureStartUs));
  view.setUint32(68, Math.round(options.sampleRateHz), true);
  view.setUint8(72, 2);
  view.setUint8(73, 0);
  view.setUint8(74, 0);
  view.setUint8(75, 0);
  view.setUint8(76, options.ecgUnit ?? 0);
  view.setUint8(77, options.ppgUnit ?? 0);
  view.setUint8(78, options.adcBits ?? 16);
  view.setUint8(79, 0);
  view.setFloat32(80, options.ecgScale ?? 1, true);
  view.setFloat32(84, options.ecgOffset ?? 0, true);
  view.setFloat32(88, options.ppgScale ?? 1, true);
  view.setFloat32(92, options.ppgOffset ?? 0, true);
  view.setUint32(96, ecgCount, true);
  view.setUint32(100, ppgCount, true);
  view.setUint32(104, 0, true);
  view.setUint32(108, ecgCount * 2, true);
  view.setUint32(112, payloadLength, true);

  let cursor = CTB1_HEADER_BYTES;
  for (let i = 0; i < ecgCount; i += 1) {
    view.setInt16(cursor, toInt16(options.ecg[i]), true);
    cursor += 2;
  }
  for (let i = 0; i < ppgCount; i += 1) {
    view.setInt16(cursor, toInt16(options.ppg[i]), true);
    cursor += 2;
  }

  const payload = bytes.subarray(CTB1_HEADER_BYTES, CTB1_HEADER_BYTES + payloadLength);
  const checksum = crc32(payload);
  view.setUint32(116, checksum, true);
  view.setUint32(120, 0, true);
  view.setUint32(124, 0, true);

  const digest = hasherOf(bytes.subarray(0, CTB1_HEADER_BYTES + payloadLength));
  bytes.set(digest, CTB1_HEADER_BYTES + payloadLength);

  return {
    bytes,
    packetId: uuidText(bytes, 12),
    sha256: Array.from(digest, (value) => value.toString(16).padStart(2, '0')).join(''),
    crc32: checksum,
    ecgCount,
    ppgCount,
    sampleRateHz: Math.round(options.sampleRateHz),
    captureStartUs: Math.round(options.captureStartUs),
  };
}

export function readCaptureHeader(bytes: Uint8Array): CaptureHeader {
  if (bytes.length < CTB1_HEADER_BYTES + CTB1_TRAILER_BYTES) throw new Error('Capture is truncated.');
  if (String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]) !== CTB1_MAGIC) {
    throw new Error('Capture does not use the CardioSynX format.');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint16(4, true) !== CTB1_VERSION) throw new Error('Unsupported capture version.');
  if (view.getUint16(6, true) !== CTB1_HEADER_BYTES) throw new Error('Capture header is invalid.');
  const payloadLength = view.getUint32(112, true);
  const total = CTB1_HEADER_BYTES + payloadLength + CTB1_TRAILER_BYTES;
  if (bytes.length !== total) throw new Error('Capture length does not match its header.');
  const payload = bytes.subarray(CTB1_HEADER_BYTES, CTB1_HEADER_BYTES + payloadLength);
  const expectedCrc = view.getUint32(116, true);
  const actualCrc = crc32(payload);
  if (actualCrc !== expectedCrc) throw new Error('Capture checksum failed.');
  const digest = hasherOf(bytes.subarray(0, CTB1_HEADER_BYTES + payloadLength));
  const expectedDigest = bytes.subarray(CTB1_HEADER_BYTES + payloadLength);
  for (let i = 0; i < CTB1_TRAILER_BYTES; i += 1) {
    if (digest[i] !== expectedDigest[i]) throw new Error('Capture integrity check failed.');
  }
  return {
    packetId: uuidText(bytes, 12),
    patientId: uuidText(bytes, 28),
    deviceId: uuidText(bytes, 44),
    captureStartUs: readU64(view, 60),
    sampleRateHz: view.getUint32(68, true),
    layout: view.getUint8(72),
    ecgCount: view.getUint32(96, true),
    ppgCount: view.getUint32(100, true),
    payloadLength,
    ecgScale: view.getFloat32(80, true),
    ecgOffset: view.getFloat32(84, true),
    ppgScale: view.getFloat32(88, true),
    ppgOffset: view.getFloat32(92, true),
    ecgEncoding: view.getUint8(74),
    ppgEncoding: view.getUint8(75),
    ecgUnit: view.getUint8(76),
    ppgUnit: view.getUint8(77),
    adcBits: view.getUint8(78),
    flags: view.getUint32(8, true),
    crc32: actualCrc,
    sha256: Array.from(digest, (value) => value.toString(16).padStart(2, '0')).join(''),
  };
}

/** Re-signs a wearable-built packet for this patient and registered device. */
export function reidentifyCapture(bytes: Uint8Array, patientId: string, deviceId: string): Uint8Array {
  readCaptureHeader(bytes);
  const out = bytes.slice();
  out.set(uuidBytes(patientId, 'Patient id'), 28);
  out.set(uuidBytes(deviceId, 'Device id'), 44);
  const payloadLength = new DataView(out.buffer, out.byteOffset, out.byteLength).getUint32(112, true);
  const bodyEnd = CTB1_HEADER_BYTES + payloadLength;
  const digest = hasherOf(out.subarray(0, bodyEnd));
  out.set(digest, bodyEnd);
  readCaptureHeader(out);
  return out;
}

export interface DecodedCaptureSamples {
  ecg: Float64Array;
  ppg: Float64Array;
  sampleRateHz: number;
}

/** Decodes int16/float32 channels for live display. */
export function decodeCaptureSamples(bytes: Uint8Array): DecodedCaptureSamples {
  const header = readCaptureHeader(bytes);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const decode = (start: number, count: number, encoding: number, scale: number, offset: number) => {
    const out = new Float64Array(count);
    const step = encoding === 0 ? 2 : 4;
    for (let i = 0; i < count; i += 1) {
      out[i] =
        encoding === 0
          ? view.getInt16(start + i * step, true) * scale + offset
          : view.getFloat32(start + i * step, true) * scale + offset;
    }
    return out;
  };
  const ecgStart = CTB1_HEADER_BYTES;
  const ppgStart = CTB1_HEADER_BYTES + header.ecgCount * (header.ecgEncoding === 0 ? 2 : 4);
  return {
    ecg: decode(ecgStart, header.ecgCount, header.ecgEncoding, header.ecgScale, header.ecgOffset),
    ppg: decode(ppgStart, header.ppgCount, header.ppgEncoding, header.ppgScale, header.ppgOffset),
    sampleRateHz: header.sampleRateHz,
  };
}

export function uuidFromText(value: string, label: string): string {
  uuidBytes(value, label);
  return value;
}
