"""Canonical encoder/parser for the CardioTwin binary sensor packet v1.

Only this module may inspect raw ``.bin`` bytes. Routes, agents, mobile
gateways, and tests call ``encode_packet``/``decode_packet``; no route-local
byte parsing is permitted.

The parser never fabricates samples. Every malformed, truncated, unsupported,
or out-of-range packet raises ``PacketRejected`` with a stable reason code.
"""

from __future__ import annotations

import hashlib
import math
import uuid
import zlib
from typing import Any, Dict, Optional, Tuple

import numpy as np

from sensor.binary_packet_schema import (
    ECG_UNITS,
    HEADER_LENGTH,
    HEADER_STRUCT,
    KNOWN_FLAGS,
    MAGIC,
    MAX_ADC_BITS,
    MAX_PACKET_BYTES,
    MAX_SAMPLE_RATE_HZ,
    MIN_ADC_BITS,
    MIN_SAMPLE_RATE_HZ,
    MIN_WINDOW_SECONDS,
    PPG_UNITS,
    TRAILER_LENGTH,
    BinarySensorPacket,
    ChannelLayout,
    Encoding,
    PacketFlag,
    PacketMetadata,
    PacketRejected,
    RejectionCode,
    SyncConvention,
    Unit,
    value_limits,
)


def _reject(code: RejectionCode, message: str, **details: Any) -> None:
    raise PacketRejected(code, message, details or None)


def _coerce_encoding(value: Any, name: str) -> Encoding:
    try:
        return Encoding(int(value))
    except (TypeError, ValueError):
        _reject(RejectionCode.BAD_ENCODING,
                f"{name} must be 0 (int16) or 1 (float32)", value=value)


def _coerce_unit(value: Any, name: str) -> Unit:
    try:
        return Unit(int(value))
    except (TypeError, ValueError):
        _reject(RejectionCode.BAD_UNIT, f"{name} is not a supported unit",
                value=value)


def _coerce_sync(value: Any) -> SyncConvention:
    try:
        return SyncConvention(int(value))
    except (TypeError, ValueError):
        _reject(RejectionCode.BAD_SYNC,
                "unsupported inter-channel synchronization convention",
                value=value)


def _coerce_uuid(value: Any, code: RejectionCode, name: str) -> uuid.UUID:
    try:
        if isinstance(value, uuid.UUID):
            return value
        return uuid.UUID(str(value))
    except (TypeError, ValueError, AttributeError):
        _reject(code, f"{name} must be a UUID", value=str(value))


def _finite_float(value: Any, code: RejectionCode, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        _reject(code, f"{name} must be a number", value=value)
    if not math.isfinite(out):
        _reject(code, f"{name} must be finite", value=value)
    return out


def _validate_unit_for_channel(channel: str, unit: Unit) -> None:
    allowed = ECG_UNITS if channel == "ecg" else PPG_UNITS
    if unit not in allowed:
        _reject(RejectionCode.BAD_UNIT,
                f"unit {unit.name.lower()} is not valid for {channel}",
                channel=channel, unit=unit.name.lower())


def _validate_scale(scale: float, offset: float, channel: str) -> None:
    if not math.isfinite(scale) or scale == 0.0:
        _reject(RejectionCode.BAD_SCALING,
                f"{channel} scale must be finite and non-zero",
                channel=channel, scale=scale)
    if not math.isfinite(offset):
        _reject(RejectionCode.BAD_SCALING,
                f"{channel} offset must be finite", channel=channel,
                offset=offset)


def _as_samples(values: Any, channel: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        _reject(RejectionCode.NON_FINITE,
                f"{channel} samples must be numeric", channel=channel)
    if array.ndim != 1:
        _reject(RejectionCode.BAD_LENGTH,
                f"{channel} samples must be one-dimensional", channel=channel,
                ndim=array.ndim)
    if array.size == 0:
        _reject(RejectionCode.EMPTY, f"{channel} channel is empty",
                channel=channel)
    if not np.all(np.isfinite(array)):
        _reject(RejectionCode.NON_FINITE,
                f"{channel} contains NaN or Inf", channel=channel)
    return array


def _encode_channel(values: np.ndarray, channel: str, encoding: Encoding,
                    unit: Unit, scale: float, offset: float,
                    adc_bits: int) -> Tuple[np.ndarray, bytes]:
    _validate_unit_for_channel(channel, unit)
    _validate_scale(scale, offset, channel)
    raw = (values - offset) / scale
    if not np.all(np.isfinite(raw)):
        _reject(RejectionCode.BAD_SCALING,
                f"{channel} scaling produced non-finite encoded values",
                channel=channel)

    if encoding is Encoding.INT16:
        if adc_bits > 16:
            _reject(RejectionCode.BAD_ADC_BITS,
                    "int16 encoding cannot represent more than 16 ADC bits",
                    channel=channel, adc_bits=adc_bits)
        if unit is Unit.ADC:
            lo = -(2 ** (adc_bits - 1))
            hi = (2 ** (adc_bits - 1)) - 1
        else:
            lo, hi = -32768, 32767
        rounded = np.rint(raw)
        if np.any(rounded < lo) or np.any(rounded > hi):
            _reject(RejectionCode.OUT_OF_RANGE,
                    f"{channel} value cannot be represented as int16",
                    channel=channel, min=float(np.min(rounded)),
                    max=float(np.max(rounded)), allowed=[lo, hi])
        return rounded.astype(np.int16), rounded.astype("<i2").tobytes()

    if not np.all(np.abs(raw) <= np.finfo(np.float32).max):
        _reject(RejectionCode.OUT_OF_RANGE,
                f"{channel} value exceeds float32 range", channel=channel)
    encoded = raw.astype("<f4")
    return raw.astype(np.float64), encoded.tobytes()


def encode_packet(
    ecg: Any = None,
    ppg: Any = None,
    *,
    packet_id: Any,
    patient_id: Any,
    device_id: Any,
    capture_start_us: int,
    sample_rate_hz: int,
    ecg_encoding: Any = Encoding.INT16,
    ppg_encoding: Any = Encoding.INT16,
    ecg_unit: Any = Unit.ADC,
    ppg_unit: Any = Unit.ADC,
    ecg_scale: float = 1.0,
    ecg_offset: float = 0.0,
    ppg_scale: float = 1.0,
    ppg_offset: float = 0.0,
    adc_bits: int = 16,
    sync: Any = SyncConvention.SIMULTANEOUS_FIRST_SAMPLE,
    flags: int = 0,
) -> bytes:
    """Encode samples into a deterministic v1 packet.

    ``flags`` may only request raw retention; ECG/PPG presence bits are derived
    from the supplied arrays so a header can never disagree with the payload.
    """
    packet_uuid = _coerce_uuid(packet_id, RejectionCode.BAD_PACKET_ID,
                               "packet_id")
    patient_uuid = _coerce_uuid(patient_id, RejectionCode.BAD_PATIENT_REF,
                                "patient_id")
    device_uuid = _coerce_uuid(device_id, RejectionCode.BAD_DEVICE_REF,
                               "device_id")

    try:
        capture_us = int(capture_start_us)
        rate = int(sample_rate_hz)
        bits = int(adc_bits)
        flag_value = int(flags)
    except (TypeError, ValueError):
        _reject(RejectionCode.BAD_HEADER,
                "capture timestamp, sample rate, ADC bits, and flags must "
                "be integers")

    if capture_us <= 0:
        _reject(RejectionCode.BAD_TIMESTAMP,
                "capture_start_us must be a positive UTC epoch value",
                capture_start_us=capture_us)
    if not (MIN_SAMPLE_RATE_HZ <= rate <= MAX_SAMPLE_RATE_HZ):
        _reject(RejectionCode.BAD_SAMPLE_RATE,
                f"sample_rate_hz must be in [{MIN_SAMPLE_RATE_HZ}, "
                f"{MAX_SAMPLE_RATE_HZ}]", sample_rate_hz=rate)
    if not (MIN_ADC_BITS <= bits <= MAX_ADC_BITS):
        _reject(RejectionCode.BAD_ADC_BITS,
                f"adc_bits must be in [{MIN_ADC_BITS}, {MAX_ADC_BITS}]",
                adc_bits=bits)

    unknown = flag_value & ~int(KNOWN_FLAGS)
    if unknown:
        _reject(RejectionCode.UNSUPPORTED_FLAGS,
                "packet requests unsupported feature flags", flags=flag_value)
    if flag_value & int(PacketFlag.RAW_RETENTION_REQUESTED):
        flags_out = int(PacketFlag.RAW_RETENTION_REQUESTED)
    else:
        flags_out = 0

    ecg_encoding = _coerce_encoding(ecg_encoding, "ecg_encoding")
    ppg_encoding = _coerce_encoding(ppg_encoding, "ppg_encoding")
    ecg_unit = _coerce_unit(ecg_unit, "ecg_unit")
    ppg_unit = _coerce_unit(ppg_unit, "ppg_unit")
    sync_value = _coerce_sync(sync)

    ecg_array = _as_samples(ecg, "ecg") if ecg is not None else None
    ppg_array = _as_samples(ppg, "ppg") if ppg is not None else None
    if ecg_array is None and ppg_array is None:
        _reject(RejectionCode.MISSING_CHANNEL,
                "packet contains neither ECG nor PPG")

    if ecg_array is not None:
        layout = (ChannelLayout.ECG_PPG if ppg_array is not None
                  else ChannelLayout.ECG)
        flags_out |= int(PacketFlag.HAS_ECG)
        _, ecg_bytes = _encode_channel(ecg_array, "ecg", ecg_encoding,
                                       ecg_unit, float(ecg_scale),
                                       float(ecg_offset), bits)
    else:
        layout = ChannelLayout.PPG
        ecg_bytes = b""

    if ppg_array is not None:
        flags_out |= int(PacketFlag.HAS_PPG)
        _, ppg_bytes = _encode_channel(ppg_array, "ppg", ppg_encoding,
                                       ppg_unit, float(ppg_scale),
                                       float(ppg_offset), bits)
    else:
        ppg_bytes = b""

    payload = ecg_bytes + ppg_bytes
    if len(payload) + HEADER_LENGTH + TRAILER_LENGTH > MAX_PACKET_BYTES:
        _reject(RejectionCode.TOO_LARGE,
                "packet exceeds the maximum supported size",
                size=len(payload) + HEADER_LENGTH + TRAILER_LENGTH,
                max_bytes=MAX_PACKET_BYTES)

    ecg_count = int(ecg_array.size) if ecg_array is not None else 0
    ppg_count = int(ppg_array.size) if ppg_array is not None else 0
    ecg_offset_bytes = 0
    ppg_offset_bytes = len(ecg_bytes) if ppg_array is not None else 0
    crc = zlib.crc32(payload) & 0xFFFFFFFF

    header = HEADER_STRUCT.pack(
        MAGIC,
        1,
        HEADER_LENGTH,
        flags_out,
        packet_uuid.bytes,
        patient_uuid.bytes,
        device_uuid.bytes,
        capture_us,
        rate,
        int(layout),
        0,
        int(ecg_encoding),
        int(ppg_encoding),
        int(ecg_unit),
        int(ppg_unit),
        bits,
        int(sync_value),
        float(ecg_scale),
        float(ecg_offset),
        float(ppg_scale),
        float(ppg_offset),
        ecg_count,
        ppg_count,
        ecg_offset_bytes,
        ppg_offset_bytes,
        len(payload),
        crc,
        0,
        b"\x00\x00\x00\x00",
    )
    if len(header) != HEADER_LENGTH:
        _reject(RejectionCode.INTERNAL,
                "header encoder produced an unexpected length",
                length=len(header))
    body = header + payload
    return body + hashlib.sha256(body).digest()


def _validate_header_values(
    version: int,
    header_length: int,
    flags: int,
    rate: int,
    layout_value: int,
    endian: int,
    ecg_enc_value: int,
    ppg_enc_value: int,
    ecg_unit_value: int,
    ppg_unit_value: int,
    bits: int,
    sync_value: int,
    ecg_count: int,
    ppg_count: int,
    ecg_offset_bytes: int,
    ppg_offset_bytes: int,
    payload_length: int,
    reserved_flags: int,
    reserved: bytes,
    capture_us: int,
) -> Tuple[ChannelLayout, Encoding, Encoding, Unit, Unit, SyncConvention]:
    if version != 1:
        _reject(RejectionCode.UNSUPPORTED_VERSION,
                "unsupported binary packet version", version=version)
    if header_length != HEADER_LENGTH:
        _reject(RejectionCode.BAD_HEADER_LENGTH,
                f"header_length must be {HEADER_LENGTH}",
                header_length=header_length)
    if flags & ~int(KNOWN_FLAGS):
        _reject(RejectionCode.UNSUPPORTED_FLAGS,
                "packet contains unsupported feature flags", flags=flags)
    if reserved_flags != 0 or any(reserved):
        _reject(RejectionCode.BAD_RESERVED,
                "reserved header fields must be zero",
                reserved_flags=reserved_flags,
                reserved=list(reserved))

    try:
        layout = ChannelLayout(layout_value)
    except ValueError:
        _reject(RejectionCode.BAD_CHANNEL_LAYOUT,
                "invalid channel layout", channel_layout=layout_value)
    if endian != 0:
        _reject(RejectionCode.BAD_ENDIAN,
                "only little-endian packets are supported", endian=endian)
    try:
        ecg_encoding = Encoding(ecg_enc_value)
        ppg_encoding = Encoding(ppg_enc_value)
    except ValueError:
        _reject(RejectionCode.BAD_ENCODING,
                "invalid channel encoding",
                ecg_encoding=ecg_enc_value, ppg_encoding=ppg_enc_value)
    try:
        ecg_unit = Unit(ecg_unit_value)
        ppg_unit = Unit(ppg_unit_value)
    except ValueError:
        _reject(RejectionCode.BAD_UNIT, "invalid channel unit",
                ecg_unit=ecg_unit_value, ppg_unit=ppg_unit_value)
    if ecg_unit not in ECG_UNITS:
        _reject(RejectionCode.BAD_UNIT,
                "ECG unit is not supported", ecg_unit=ecg_unit.name.lower())
    if ppg_unit not in PPG_UNITS:
        _reject(RejectionCode.BAD_UNIT,
                "PPG unit is not supported", ppg_unit=ppg_unit.name.lower())

    if not (MIN_ADC_BITS <= bits <= MAX_ADC_BITS):
        _reject(RejectionCode.BAD_ADC_BITS,
                f"adc_bits must be in [{MIN_ADC_BITS}, {MAX_ADC_BITS}]",
                adc_bits=bits)
    if ecg_encoding is Encoding.INT16 and bits > 16:
        _reject(RejectionCode.BAD_ADC_BITS,
                "int16 ECG encoding cannot use more than 16 bits",
                adc_bits=bits)
    if ppg_encoding is Encoding.INT16 and bits > 16:
        _reject(RejectionCode.BAD_ADC_BITS,
                "int16 PPG encoding cannot use more than 16 bits",
                adc_bits=bits)
    try:
        sync = SyncConvention(sync_value)
    except ValueError:
        _reject(RejectionCode.BAD_SYNC,
                "unsupported inter-channel synchronization convention",
                sync=sync_value)
    if not (MIN_SAMPLE_RATE_HZ <= rate <= MAX_SAMPLE_RATE_HZ):
        _reject(RejectionCode.BAD_SAMPLE_RATE,
                f"sample_rate_hz must be in [{MIN_SAMPLE_RATE_HZ}, "
                f"{MAX_SAMPLE_RATE_HZ}]", sample_rate_hz=rate)
    if capture_us <= 0:
        _reject(RejectionCode.BAD_TIMESTAMP,
                "capture_start_us must be a positive UTC epoch value",
                capture_start_us=capture_us)

    has_ecg = layout.has_ecg
    has_ppg = layout.has_ppg
    if bool(flags & int(PacketFlag.HAS_ECG)) != has_ecg or \
            bool(flags & int(PacketFlag.HAS_PPG)) != has_ppg:
        _reject(RejectionCode.CHANNEL_FLAG_MISMATCH,
                "channel flags disagree with channel layout", flags=flags,
                channel_layout=layout.name.lower())
    if has_ecg and ecg_count <= 0:
        _reject(RejectionCode.MISSING_CHANNEL,
                "ECG channel is declared but contains no samples")
    if has_ppg and ppg_count <= 0:
        _reject(RejectionCode.MISSING_CHANNEL,
                "PPG channel is declared but contains no samples")
    if not has_ecg and ecg_count:
        _reject(RejectionCode.CHANNEL_COUNT_MISMATCH,
                "ECG samples exist without an ECG channel flag")
    if not has_ppg and ppg_count:
        _reject(RejectionCode.CHANNEL_COUNT_MISMATCH,
                "PPG samples exist without a PPG channel flag")

    ecg_bytes = ecg_count * ecg_encoding.itemsize
    ppg_bytes = ppg_count * ppg_encoding.itemsize
    if ecg_offset_bytes != 0:
        _reject(RejectionCode.BAD_OFFSETS,
                "ECG payload must start at offset 0",
                ecg_offset_bytes=ecg_offset_bytes)
    if has_ppg:
        expected_ppg_offset = ecg_bytes if has_ecg else 0
        if ppg_offset_bytes != expected_ppg_offset:
            _reject(RejectionCode.BAD_OFFSETS,
                    "PPG payload offset is inconsistent with ECG length",
                    ppg_offset_bytes=ppg_offset_bytes,
                    expected=expected_ppg_offset)
    elif ppg_offset_bytes != 0 and ppg_count == 0:
        _reject(RejectionCode.BAD_OFFSETS,
                "PPG offset must be zero when no PPG channel is present",
                ppg_offset_bytes=ppg_offset_bytes)

    expected_payload = ecg_bytes + ppg_bytes
    if payload_length != expected_payload:
        _reject(RejectionCode.BAD_LENGTH,
                "payload_length does not match channel sample counts",
                payload_length=payload_length, expected=expected_payload)
    return layout, ecg_encoding, ppg_encoding, ecg_unit, ppg_unit, sync


def _decode_channel(payload: bytes, start: int, count: int,
                    encoding: Encoding, unit: Unit, scale: float,
                    offset: float, bits: int, channel: str
                    ) -> Tuple[np.ndarray, np.ndarray]:
    end = start + count * encoding.itemsize
    chunk = payload[start:end]
    if len(chunk) != count * encoding.itemsize:
        _reject(RejectionCode.BAD_LENGTH,
                f"{channel} sample region is out of bounds",
                channel=channel, start=start, count=count)
    if encoding is Encoding.INT16:
        raw = np.frombuffer(chunk, dtype="<i2")
    else:
        raw = np.frombuffer(chunk, dtype="<f4")
    raw64 = raw.astype(np.float64)
    if not np.all(np.isfinite(raw64)):
        _reject(RejectionCode.NON_FINITE,
                f"{channel} contains NaN or Inf", channel=channel)
    if encoding is Encoding.INT16 and unit is Unit.ADC:
        lo = -(2 ** (bits - 1))
        hi = (2 ** (bits - 1)) - 1
        if np.any(raw64 < lo) or np.any(raw64 > hi):
            _reject(RejectionCode.OUT_OF_RANGE,
                    f"{channel} ADC sample exceeds declared resolution",
                    channel=channel, adc_bits=bits, min=float(raw64.min()),
                    max=float(raw64.max()))
    _validate_scale(scale, offset, channel)
    decoded = raw64 * scale + offset
    if not np.all(np.isfinite(decoded)):
        _reject(RejectionCode.NON_FINITE,
                f"{channel} scaling produced NaN or Inf", channel=channel)
    lo, hi = value_limits(channel, unit)
    if np.any(decoded < lo) or np.any(decoded > hi):
        _reject(RejectionCode.OUT_OF_RANGE,
                f"{channel} decoded samples exceed the documented range",
                channel=channel, unit=unit.name.lower(), min=float(decoded.min()),
                max=float(decoded.max()), allowed=[lo, hi])
    return decoded, raw64


def decode_packet(data: Any, *, max_bytes: int = MAX_PACKET_BYTES,
                  min_window_seconds: float = MIN_WINDOW_SECONDS
                  ) -> BinarySensorPacket:
    """Validate and decode a v1 packet into float64 arrays."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        _reject(RejectionCode.BAD_HEADER,
                "packet must be bytes-like")
    raw_data = bytes(data)
    if not raw_data:
        _reject(RejectionCode.EMPTY, "packet is empty")
    if len(raw_data) > max_bytes:
        _reject(RejectionCode.TOO_LARGE,
                "packet exceeds the maximum supported size",
                size=len(raw_data), max_bytes=max_bytes)
    if len(raw_data) < HEADER_LENGTH + TRAILER_LENGTH:
        _reject(RejectionCode.TRUNCATED,
                "packet is shorter than header plus trailer",
                size=len(raw_data),
                minimum=HEADER_LENGTH + TRAILER_LENGTH)

    try:
        fields = HEADER_STRUCT.unpack(raw_data[:HEADER_LENGTH])
    except Exception as exc:  # pragma: no cover - struct length is fixed
        _reject(RejectionCode.BAD_HEADER,
                f"header could not be unpacked: {exc}")
    (
        magic,
        version,
        header_length,
        flags,
        packet_bytes,
        patient_bytes,
        device_bytes,
        capture_us,
        rate,
        layout_value,
        endian,
        ecg_enc_value,
        ppg_enc_value,
        ecg_unit_value,
        ppg_unit_value,
        bits,
        sync_value,
        ecg_scale,
        ecg_offset,
        ppg_scale,
        ppg_offset,
        ecg_count,
        ppg_count,
        ecg_offset_bytes,
        ppg_offset_bytes,
        payload_length,
        crc32,
        reserved_flags,
        reserved,
    ) = fields

    if magic != MAGIC:
        _reject(RejectionCode.BAD_MAGIC,
                "packet magic does not match CTB1", magic=magic.hex())

    (layout, ecg_encoding, ppg_encoding, ecg_unit, ppg_unit,
     sync) = _validate_header_values(
        version, header_length, flags, rate, layout_value, endian,
        ecg_enc_value, ppg_enc_value, ecg_unit_value, ppg_unit_value, bits,
        sync_value, ecg_count, ppg_count, ecg_offset_bytes,
        ppg_offset_bytes, payload_length, reserved_flags, reserved, capture_us)

    expected_total = HEADER_LENGTH + payload_length + TRAILER_LENGTH
    if len(raw_data) < expected_total:
        _reject(RejectionCode.TRUNCATED,
                "packet is shorter than the declared payload",
                size=len(raw_data), expected=expected_total)
    if len(raw_data) > expected_total:
        _reject(RejectionCode.EXTRA_BYTES,
                "packet contains bytes beyond the declared payload",
                size=len(raw_data), expected=expected_total)

    payload = raw_data[HEADER_LENGTH:HEADER_LENGTH + payload_length]
    trailer = raw_data[HEADER_LENGTH + payload_length:]
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != crc32:
        _reject(RejectionCode.BAD_CRC32,
                "payload CRC32 does not match the header",
                expected=crc32, actual=actual_crc)
    digest = hashlib.sha256(
        raw_data[:HEADER_LENGTH + payload_length]).digest()
    if digest != trailer:
        _reject(RejectionCode.BAD_SHA256,
                "packet integrity trailer does not match SHA-256")

    has_ecg = layout.has_ecg
    has_ppg = layout.has_ppg
    if not has_ecg and not has_ppg:
        _reject(RejectionCode.BAD_CHANNEL_LAYOUT,
                "packet has no channels", channel_layout=layout.name.lower())

    ecg = raw_ecg = None
    ppg = raw_ppg = None
    if has_ecg:
        ecg, raw_ecg = _decode_channel(
            payload, ecg_offset_bytes, ecg_count, ecg_encoding, ecg_unit,
            float(ecg_scale), float(ecg_offset), bits, "ecg")
    if has_ppg:
        ppg, raw_ppg = _decode_channel(
            payload, ppg_offset_bytes, ppg_count, ppg_encoding, ppg_unit,
            float(ppg_scale), float(ppg_offset), bits, "ppg")

    minimum_samples = max(1, int(math.ceil(
        float(min_window_seconds) * float(rate))))
    if has_ecg and ecg_count < minimum_samples:
        _reject(RejectionCode.TOO_SHORT,
                "ECG window is shorter than the minimum duration",
                channel="ecg", samples=ecg_count,
                minimum_samples=minimum_samples,
                min_window_seconds=min_window_seconds)
    if has_ppg and ppg_count < minimum_samples:
        _reject(RejectionCode.TOO_SHORT,
                "PPG window is shorter than the minimum duration",
                channel="ppg", samples=ppg_count,
                minimum_samples=minimum_samples,
                min_window_seconds=min_window_seconds)

    try:
        packet_uuid = uuid.UUID(bytes=packet_bytes)
        patient_uuid = uuid.UUID(bytes=patient_bytes)
        device_uuid = uuid.UUID(bytes=device_bytes)
    except ValueError:
        _reject(RejectionCode.BAD_PACKET_ID,
                "packet, patient, or device UUID is malformed")

    metadata = PacketMetadata(
        packet_id=packet_uuid,
        patient_id=patient_uuid,
        device_id=device_uuid,
        capture_start_us=int(capture_us),
        sample_rate_hz=int(rate),
        channel_layout=layout,
        ecg_encoding=ecg_encoding,
        ppg_encoding=ppg_encoding,
        ecg_unit=ecg_unit,
        ppg_unit=ppg_unit,
        adc_bits=int(bits),
        sync=sync,
        flags=int(flags),
        ecg_scale=float(ecg_scale),
        ecg_offset=float(ecg_offset),
        ppg_scale=float(ppg_scale),
        ppg_offset=float(ppg_offset),
        ecg_count=int(ecg_count),
        ppg_count=int(ppg_count),
        payload_length=int(payload_length),
        payload_crc32=int(crc32),
        payload_sha256=digest.hex(),
        format_version=int(version),
    )
    return BinarySensorPacket(
        metadata=metadata, ecg=ecg, ppg=ppg,
        raw_ecg=raw_ecg, raw_ppg=raw_ppg)


def parse_packet(data: Any, **kwargs: Any) -> BinarySensorPacket:
    """Alias retained for callers that prefer parser terminology."""
    return decode_packet(data, **kwargs)


def packet_sha256(data: Any) -> str:
    """SHA-256 of the complete packet bytes for idempotency/duplicate checks."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        _reject(RejectionCode.BAD_HEADER, "packet must be bytes-like")
    return hashlib.sha256(bytes(data)).hexdigest()


def read_packet_file(path: Any, *, max_bytes: int = MAX_PACKET_BYTES
                     ) -> BinarySensorPacket:
    try:
        with open(path, "rb") as handle:
            data = handle.read(max_bytes + 1)
    except OSError as exc:
        _reject(RejectionCode.BAD_HEADER,
                f"packet file could not be read: {exc}")
    return decode_packet(data, max_bytes=max_bytes)


__all__ = [
    "decode_packet",
    "encode_packet",
    "packet_sha256",
    "parse_packet",
    "read_packet_file",
]
