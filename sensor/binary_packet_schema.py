"""CardioTwin binary sensor packet format v1 (schema constants only).

This module is the single source of truth for the on-wire packet layout. It
contains no parsing logic: `sensor/binary_packet.py` is the only module allowed
to turn bytes into samples, and every device/gateway/test must use its encoder.

Wire layout (all integers little-endian, no padding)::

    offset  size  field
    ------  ----  ---------------------------------------------------------
    0       4     magic  b"CTB1"
    4       2     format_version (1)
    6       2     header_length (128)
    8       4     flags (bit0 ECG, bit1 PPG, bit2 raw retention requested)
    12      16    packet UUID (RFC 4122 bytes)
    28      16    patient reference UUID
    44      16    device UUID
    60      8     capture_start_us (UTC epoch microseconds, uint64)
    68      4     sample_rate_hz (uint32)
    72      1     channel_layout (0=ECG, 1=PPG, 2=ECG+PPG)
    73      1     endian (0=little)
    74      1     ecg_encoding (0=int16, 1=float32)
    75      1     ppg_encoding (0=int16, 1=float32)
    76      1     ecg_unit (0=adc, 1=mV, 2=V, 3=normalized)
    77      1     ppg_unit (0=adc, 1=a.u., 2=V, 3=normalized)
    78      1     adc_bits
    79      1     sync convention (0=simultaneous first sample)
    80      4     ecg_scale float32   (decoded = raw * scale + offset)
    84      4     ecg_offset float32
    88      4     ppg_scale float32
    92      4     ppg_offset float32
    96      4     ecg_count (uint32)
    100     4     ppg_count (uint32)
    104     4     ecg_offset_bytes (from payload start)
    108     4     ppg_offset_bytes
    112     4     payload_length (uint32)
    116     4     payload_crc32 (uint32, zlib CRC-32)
    120     4     reserved_flags (must be 0 in v1)
    124     4     reserved bytes (must be 0 in v1)
    128     N     payload (ECG samples then PPG samples)
    128+N   32    SHA-256 over header + payload

There is no Base64 and no JSON numeric sample array in the normal protocol.
JSON is used only for metadata, responses, and status fields.
"""

from __future__ import annotations

import struct
import uuid
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any, Dict, Optional, Tuple

import numpy as np

MAGIC = b"CTB1"
FORMAT_VERSION = 1
HEADER_LENGTH = 128
TRAILER_LENGTH = 32

# The parser, encoder, upload route, and tests all share this struct so a
# header cannot drift from the documentation.
HEADER_STRUCT = struct.Struct(
    "<4sHH I 16s16s16s Q I B B B B B B B B f f f f I I I I I I I 4s"
)

MAX_PACKET_BYTES = 64 * 1024 * 1024
MIN_SAMPLE_RATE_HZ = 1
MAX_SAMPLE_RATE_HZ = 4000
MIN_ADC_BITS = 1
MAX_ADC_BITS = 32

# Must stay equal to twin.state_schema.MIN_WINDOW_SECONDS. Kept local so the
# sensor protocol does not import the twin package; a test asserts equality.
MIN_WINDOW_SECONDS = 1.0

# Decoded-value sanity bounds. These are protocol validation limits, not
# clinical thresholds, and are documented in docs/data_contracts.md.
VALUE_LIMITS: Dict["Unit", Dict[str, Tuple[float, float]]] = {}


class ChannelLayout(IntEnum):
    ECG = 0
    PPG = 1
    ECG_PPG = 2

    @property
    def has_ecg(self) -> bool:
        return self in (ChannelLayout.ECG, ChannelLayout.ECG_PPG)

    @property
    def has_ppg(self) -> bool:
        return self in (ChannelLayout.PPG, ChannelLayout.ECG_PPG)


class Encoding(IntEnum):
    INT16 = 0
    FLOAT32 = 1

    @property
    def itemsize(self) -> int:
        return 2 if self is Encoding.INT16 else 4


class Unit(IntEnum):
    ADC = 0
    MILLIVOLT = 1
    VOLT = 2
    NORMALIZED = 3
    ARBITRARY = 4


class SyncConvention(IntEnum):
    SIMULTANEOUS_FIRST_SAMPLE = 0


class PacketFlag(IntEnum):
    HAS_ECG = 1 << 0
    HAS_PPG = 1 << 1
    RAW_RETENTION_REQUESTED = 1 << 2


KNOWN_FLAGS = (
    PacketFlag.HAS_ECG
    | PacketFlag.HAS_PPG
    | PacketFlag.RAW_RETENTION_REQUESTED
)

# ECG must be an electrical unit; PPG may be an arbitrary photometric unit.
ECG_UNITS = frozenset(
    {Unit.ADC, Unit.MILLIVOLT, Unit.VOLT, Unit.NORMALIZED})
PPG_UNITS = frozenset(
    {Unit.ADC, Unit.ARBITRARY, Unit.VOLT, Unit.NORMALIZED})


class RejectionCode(str, Enum):
    EMPTY = "empty_packet"
    TOO_LARGE = "packet_too_large"
    BAD_MAGIC = "bad_magic"
    UNSUPPORTED_VERSION = "unsupported_version"
    BAD_HEADER_LENGTH = "bad_header_length"
    TRUNCATED = "truncated_packet"
    EXTRA_BYTES = "extra_bytes"
    BAD_CRC32 = "checksum_mismatch"
    BAD_SHA256 = "integrity_mismatch"
    UNSUPPORTED_FLAGS = "unsupported_flags"
    BAD_RESERVED = "non_zero_reserved"
    BAD_CHANNEL_LAYOUT = "invalid_channel_layout"
    CHANNEL_FLAG_MISMATCH = "channel_flag_mismatch"
    MISSING_CHANNEL = "missing_channel"
    CHANNEL_COUNT_MISMATCH = "channel_count_mismatch"
    BAD_ENCODING = "invalid_channel_encoding"
    BAD_UNIT = "invalid_channel_unit"
    BAD_ENDIAN = "endian_mismatch"
    BAD_SAMPLE_RATE = "invalid_sample_rate"
    BAD_TIMESTAMP = "invalid_capture_timestamp"
    BAD_SYNC = "invalid_sync_convention"
    BAD_SCALING = "invalid_scaling"
    BAD_OFFSETS = "invalid_payload_offsets"
    BAD_LENGTH = "invalid_payload_length"
    BAD_ADC_BITS = "invalid_adc_resolution"
    BAD_PATIENT_REF = "invalid_patient_reference"
    BAD_DEVICE_REF = "invalid_device_reference"
    BAD_PACKET_ID = "invalid_packet_id"
    NON_FINITE = "non_finite_sample"
    OUT_OF_RANGE = "sample_out_of_range"
    TOO_SHORT = "window_too_short"
    BAD_HEADER = "malformed_header"
    INTERNAL = "internal_packet_error"


@dataclass(frozen=True)
class PacketMetadata:
    packet_id: uuid.UUID
    patient_id: uuid.UUID
    device_id: uuid.UUID
    capture_start_us: int
    sample_rate_hz: int
    channel_layout: ChannelLayout
    ecg_encoding: Encoding
    ppg_encoding: Encoding
    ecg_unit: Unit
    ppg_unit: Unit
    adc_bits: int
    sync: SyncConvention
    flags: int
    ecg_scale: float
    ecg_offset: float
    ppg_scale: float
    ppg_offset: float
    ecg_count: int
    ppg_count: int
    payload_length: int
    payload_crc32: int
    payload_sha256: str
    format_version: int = FORMAT_VERSION

    @property
    def has_ecg(self) -> bool:
        return self.channel_layout.has_ecg

    @property
    def has_ppg(self) -> bool:
        return self.channel_layout.has_ppg

    @property
    def raw_retention_requested(self) -> bool:
        return bool(self.flags & int(PacketFlag.RAW_RETENTION_REQUESTED))

    @property
    def capture_start_seconds(self) -> float:
        return self.capture_start_us / 1_000_000.0

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe metadata. Never contains samples or raw bytes."""
        return {
            "format": "cardiotwin-binary-sensor-packet",
            "format_version": self.format_version,
            "packet_id": str(self.packet_id),
            "patient_id": str(self.patient_id),
            "device_id": str(self.device_id),
            "capture_start_us": self.capture_start_us,
            "capture_start_seconds": self.capture_start_seconds,
            "sample_rate_hz": self.sample_rate_hz,
            "channel_layout": self.channel_layout.name.lower(),
            "ecg_encoding": self.ecg_encoding.name.lower(),
            "ppg_encoding": self.ppg_encoding.name.lower(),
            "ecg_unit": self.ecg_unit.name.lower(),
            "ppg_unit": self.ppg_unit.name.lower(),
            "adc_bits": self.adc_bits,
            "sync": "simultaneous_first_sample"
            if self.sync is SyncConvention.SIMULTANEOUS_FIRST_SAMPLE
            else self.sync.name.lower(),
            "ecg_scale": self.ecg_scale,
            "ecg_offset": self.ecg_offset,
            "ppg_scale": self.ppg_scale,
            "ppg_offset": self.ppg_offset,
            "ecg_count": self.ecg_count,
            "ppg_count": self.ppg_count,
            "payload_length": self.payload_length,
            "payload_crc32": self.payload_crc32,
            "payload_sha256": self.payload_sha256,
            "raw_retention_requested": self.raw_retention_requested,
        }


@dataclass(frozen=True)
class BinarySensorPacket:
    """Validated packet: metadata plus float64 arrays for the feature layer."""

    metadata: PacketMetadata
    ecg: Optional[np.ndarray]
    ppg: Optional[np.ndarray]
    raw_ecg: Optional[np.ndarray]
    raw_ppg: Optional[np.ndarray]

    @property
    def sample_count(self) -> int:
        counts = [c for c in (self.metadata.ecg_count,
                              self.metadata.ppg_count) if c]
        return max(counts) if counts else 0

    @property
    def duration_seconds(self) -> float:
        return self.sample_count / float(self.metadata.sample_rate_hz)

    def to_metadata_dict(self) -> Dict[str, Any]:
        return self.metadata.to_dict()


class PacketRejected(ValueError):
    """Typed rejection with a stable reason code for API error envelopes."""

    def __init__(self, code: RejectionCode, message: str,
                 details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code.value,
            "message": self.message,
            "details": self.details,
        }


def _build_value_limits() -> None:
    VALUE_LIMITS.update({
        Unit.ADC: {
            "ecg": (-pow(2, MAX_ADC_BITS - 1), pow(2, MAX_ADC_BITS - 1)),
            "ppg": (-pow(2, MAX_ADC_BITS - 1), pow(2, MAX_ADC_BITS - 1)),
        },
        Unit.MILLIVOLT: {"ecg": (-50.0, 50.0), "ppg": (-50.0, 50.0)},
        Unit.VOLT: {"ecg": (-0.05, 0.05), "ppg": (-0.05, 0.05)},
        Unit.NORMALIZED: {"ecg": (-50.0, 50.0), "ppg": (-50.0, 50.0)},
        Unit.ARBITRARY: {"ecg": (-1e7, 1e7), "ppg": (-1e7, 1e7)},
    })


_build_value_limits()


def value_limits(channel: str, unit: Unit) -> Tuple[float, float]:
    return VALUE_LIMITS[unit][channel]


def describe_format() -> Dict[str, Any]:
    """Documentation/status payload describing the versioned wire format."""
    return {
        "name": "cardiotwin-binary-sensor-packet",
        "magic": MAGIC.decode("ascii"),
        "format_version": FORMAT_VERSION,
        "header_length": HEADER_LENGTH,
        "trailer_length": TRAILER_LENGTH,
        "byte_order": "little-endian",
        "encodings": {e.name.lower(): int(e) for e in Encoding},
        "units": {u.name.lower(): int(u) for u in Unit},
        "channel_layouts": {c.name.lower(): int(c) for c in ChannelLayout},
        "sync": {s.name.lower(): int(s) for s in SyncConvention},
        "max_packet_bytes": MAX_PACKET_BYTES,
        "sample_rate_hz": {
            "min": MIN_SAMPLE_RATE_HZ,
            "max": MAX_SAMPLE_RATE_HZ,
        },
        "min_window_seconds": MIN_WINDOW_SECONDS,
        "checksum": "crc32(payload) + sha256(header+payload)",
        "scaling": "decoded = raw * scale + offset",
    }
