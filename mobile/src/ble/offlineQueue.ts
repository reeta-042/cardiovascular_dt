import AsyncStorage from '@react-native-async-storage/async-storage';
import { Directory, File, Paths } from 'expo-file-system';
import { syncPacketFiles, uploadPacket, type BatchSyncResult, type SensorUploadResult } from '../api/sensor';

const INDEX_KEY = 'cardiosynx.capture_queue.v1';
const FOLDER = 'cardiosynx';
const SUBFOLDER = 'captures';

export interface QueuedCapture {
  id: string;
  packetId: string;
  filename: string;
  uri: string;
  patientId: string;
  deviceId: string;
  captureStartUs: number;
  sampleRateHz: number;
  ecgCount: number;
  ppgCount: number;
  bytes: number;
  createdAt: number;
  attempts: number;
  lastError?: string;
}

export interface QueueSummary {
  pending: number;
  failed: number;
  captures: QueuedCapture[];
}

function packetsDirectory(): Directory {
  return new Directory(Paths.document, FOLDER, SUBFOLDER);
}

function ensurePacketsDirectory(): Directory {
  const directory = packetsDirectory();
  if (!directory.exists) {
    directory.create({ idempotent: true, intermediates: true });
  }
  return directory;
}

async function readIndex(): Promise<QueuedCapture[]> {
  try {
    const raw = await AsyncStorage.getItem(INDEX_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed.filter((item): item is QueuedCapture => !!item && typeof item === 'object' && 'id' in item);
  } catch {
    return [];
  }
}

async function writeIndex(entries: QueuedCapture[]): Promise<void> {
  await AsyncStorage.setItem(INDEX_KEY, JSON.stringify(entries));
}

async function fileExists(uri: string): Promise<boolean> {
  try {
    return new File(uri).exists;
  } catch {
    return false;
  }
}

/** Drops index rows whose file was removed by the operating system. */
async function reconcile(entries: QueuedCapture[]): Promise<QueuedCapture[]> {
  const checks = await Promise.all(entries.map(async (entry) => ((await fileExists(entry.uri)) ? entry : null)));
  const valid = checks.filter((entry): entry is QueuedCapture => entry !== null);
  if (valid.length !== entries.length) await writeIndex(valid);
  return valid;
}

export async function listQueue(patientId?: string): Promise<QueueSummary> {
  const entries = await reconcile(await readIndex());
  const scoped = patientId ? entries.filter((entry) => entry.patientId === patientId) : entries;
  const captures = scoped.slice().sort((a, b) => b.createdAt - a.createdAt);
  return {
    pending: captures.length,
    failed: captures.filter((entry) => !!entry.lastError).length,
    captures,
  };
}

export async function enqueueCapture(input: {
  bytes: Uint8Array;
  packetId: string;
  patientId: string;
  deviceId: string;
  captureStartUs: number;
  sampleRateHz: number;
  ecgCount: number;
  ppgCount: number;
}): Promise<QueuedCapture> {
  const directory = ensurePacketsDirectory();
  const filename = input.packetId + '.bin';
  const file = new File(directory, filename);
  file.create({ overwrite: true, intermediates: true });
  await file.write(input.bytes);
  const entry: QueuedCapture = {
    id: input.packetId,
    packetId: input.packetId,
    filename,
    uri: file.uri,
    patientId: input.patientId,
    deviceId: input.deviceId,
    captureStartUs: input.captureStartUs,
    sampleRateHz: input.sampleRateHz,
    ecgCount: input.ecgCount,
    ppgCount: input.ppgCount,
    bytes: input.bytes.length,
    createdAt: Date.now(),
    attempts: 0,
  };
  const entries = await readIndex();
  entries.push(entry);
  await writeIndex(entries);
  return entry;
}

async function removeEntry(id: string): Promise<void> {
  const entries = await readIndex();
  const entry = entries.find((item) => item.id === id);
  if (entry) {
    try {
      const file = new File(entry.uri);
      if (file.exists) file.delete();
    } catch {
      // The index is authoritative; a missing file means the capture is gone.
    }
  }
  await writeIndex(entries.filter((item) => item.id !== id));
}

async function markEntry(id: string, message: string): Promise<void> {
  const entries = await readIndex();
  const next = entries.map((entry) =>
    entry.id === id ? { ...entry, attempts: entry.attempts + 1, lastError: message } : entry,
  );
  await writeIndex(next);
}

export async function deleteQueuedCapture(id: string): Promise<void> {
  await removeEntry(id);
}

/** Uploads one queued capture and removes it only after the server accepts it. */
export async function uploadQueuedCapture(entry: QueuedCapture, offline = false): Promise<SensorUploadResult> {
  try {
    const result = await uploadPacket(
      { uri: entry.uri, name: entry.filename, type: 'application/octet-stream' },
      {
        patientId: entry.patientId,
        deviceId: entry.deviceId,
        idempotencyKey: entry.packetId,
        offline,
      },
    );
    await removeEntry(entry.id);
    return result;
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Upload failed.';
    await markEntry(entry.id, message);
    throw error;
  }
}

export interface SyncOutcome {
  uploaded: number;
  failed: number;
  message: string;
  details: BatchSyncResult | null;
}

/**
 * Sends every queued capture in one batch. The backend answers per file, so
 * accepted files leave the queue while rejected files keep their reason.
 */
export async function syncQueuedCaptures(patientId?: string): Promise<SyncOutcome> {
  const { captures } = await listQueue(patientId);
  if (!captures.length) return { uploaded: 0, failed: 0, message: 'Nothing is waiting to upload.', details: null };
  let details: BatchSyncResult;
  try {
    details = await syncPacketFiles(
      captures.map((entry) => ({ uri: entry.uri, name: entry.filename, type: 'application/octet-stream' })),
    );
  } catch {
    let uploaded = 0;
    let failed = 0;
    const results: BatchSyncResult['results'] = [];
    for (const entry of captures) {
      try {
        const upload = await uploadQueuedCapture(entry, true);
        uploaded += 1;
        results.push({ filename: entry.filename, status: 'accepted', duplicate: upload.duplicate, upload });
      } catch (err) {
        failed += 1;
        const msg = err instanceof Error ? err.message : 'Upload failed.';
        results.push({ filename: entry.filename, status: 'rejected', error: { message: msg } });
      }
    }
    const message =
      failed === 0
        ? uploaded + (uploaded === 1 ? ' capture uploaded.' : ' captures uploaded.')
        : uploaded + ' uploaded, ' + failed + ' need attention.';
    return { uploaded, failed, message, details: { results, count: results.length } };
  }
  let uploaded = 0;
  let failed = 0;
  for (const item of details.results) {
    const entry = captures.find((candidate) => candidate.filename === item.filename);
    if (!entry) continue;
    if (item.status === 'accepted') {
      await removeEntry(entry.id);
      uploaded += 1;
    } else {
      failed += 1;
      await markEntry(entry.id, item.error?.message || item.error?.code || 'The server rejected this capture.');
    }
  }
  const message =
    failed === 0
      ? uploaded + (uploaded === 1 ? ' capture uploaded.' : ' captures uploaded.')
      : uploaded + ' uploaded, ' + failed + ' need attention.';
  return { uploaded, failed, message, details };
}
