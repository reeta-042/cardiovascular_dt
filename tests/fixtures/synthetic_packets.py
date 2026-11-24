"""Generate synthetic binary sensor packets at test time.

No real waveform, patient identifier, or device credential belongs here. Tests
write generated packets to a temporary directory or pass the bytes directly.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from sensor.binary_packet import encode_packet
from sensor.binary_packet_schema import Encoding, Unit

FS = 125
SAMPLES = 250  # 2.0 s at 125 Hz

PACKET_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
PATIENT_ID = uuid.UUID("22222222-2222-4222-8222-222222222222")
DEVICE_ID = uuid.UUID("33333333-3333-4333-8333-333333333333")
CAPTURE_US = 1_700_000_000_000_000


def synthetic_waveforms(samples: int = SAMPLES, seed: int = 7
                        ) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(samples, dtype=np.float64) / float(FS)
    ecg = (120.0 * np.sin(2.0 * np.pi * 1.2 * t)
           + 8.0 * rng.standard_normal(samples))
    ppg = (90.0 * np.sin(2.0 * np.pi * 1.2 * t - 0.4)
           + 5.0 * rng.standard_normal(samples))
    return ecg, ppg


def build_synthetic_packet(
    *,
    samples: int = SAMPLES,
    ecg_encoding: Encoding = Encoding.INT16,
    ppg_encoding: Encoding = Encoding.INT16,
    ecg_unit: Unit = Unit.ADC,
    ppg_unit: Unit = Unit.ADC,
    sample_rate_hz: int = FS,
    packet_id: uuid.UUID = PACKET_ID,
    patient_id: uuid.UUID = PATIENT_ID,
    device_id: uuid.UUID = DEVICE_ID,
    capture_start_us: int = CAPTURE_US,
    ecg: Optional[np.ndarray] = None,
    ppg: Optional[np.ndarray] = None,
) -> bytes:
    default_ecg, default_ppg = synthetic_waveforms(samples)
    return encode_packet(
        default_ecg if ecg is None else ecg,
        default_ppg if ppg is None else ppg,
        packet_id=packet_id,
        patient_id=patient_id,
        device_id=device_id,
        capture_start_us=capture_start_us,
        sample_rate_hz=sample_rate_hz,
        ecg_encoding=ecg_encoding,
        ppg_encoding=ppg_encoding,
        ecg_unit=ecg_unit,
        ppg_unit=ppg_unit,
    )


def write_synthetic_packet(path: Path, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_synthetic_packet(**kwargs))
    return path
