let table: Uint32Array | null = null;

function getTable(): Uint32Array {
  if (table) return table;
  const next = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let value = i;
    for (let bit = 0; bit < 8; bit += 1) {
      value = value & 1 ? 0xedb88320 ^ (value >>> 1) : value >>> 1;
    }
    next[i] = value >>> 0;
  }
  table = next;
  return next;
}

/** Standard zlib/IEEE CRC-32, matching the backend packet header. */
export function crc32(bytes: Uint8Array): number {
  const lookup = getTable();
  let value = 0xffffffff;
  for (let i = 0; i < bytes.length; i += 1) {
    value = lookup[(value ^ bytes[i]) & 0xff] ^ (value >>> 8);
  }
  return (value ^ 0xffffffff) >>> 0;
}
