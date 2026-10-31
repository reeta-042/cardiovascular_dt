"""
CardioTwin -- 0D lumped Windkessel model (SINGLE source of truth).

This is the formal 0D model of the arterial circulation used everywhere in
the project:

  - Step 1 surrogate training data generation (train_surrogate.py)
  - Step 2 backbone physics bridge (frozen phi_M supervision)
  - Synthetic waveform generation (generate_synthetic_waveforms.py)
  - Deployment inference (deploy/predict.py): the backbone's predicted
    theta feeds THIS solver to produce SBP/DBP/MAP/PP and a full P(t)
    waveform for simulation/dashboard output.

Physics: two-element Windkessel ODE (circuit analogy -- pressure ~ voltage,
flow ~ current, R ~ resistance, C ~ capacitance):

    C * dP/dt + P / R = Q(t)

where Q(t) is a cardiac inflow pulse: a half-sine flow profile of duration
T_sys (EJECTION_FRAC of the cardiac period), with peak chosen so the area
under Q(t) equals Stroke Volume SV.  Parameter ranges mirror real human
physiology: R in [0.40, 2.20] mmHg*s/mL, C in [0.30, 2.00] mL/mmHg,
HR in [45, 140] bpm, SV in [30, 150] mL.

Everything in this module is numpy-only (no MindSpore), so it can be reused
on the edge/cloud without a training framework.
"""

import numpy as np

# =====================================================================
# Single source of truth for the physiological parameter ranges
# =====================================================================
R_RANGE = (0.40, 2.20)     # mmHg*s/mL : systemic vascular resistance
C_RANGE = (0.30, 2.00)     # mL/mmHg   : arterial compliance
HR_RANGE = (45.0, 140.0)   # bpm        : heart rate
SV_RANGE = (30.0, 150.0)   # mL         : stroke volume

THETA_NAMES = ["R", "C", "HR", "SV"]

# =====================================================================
# Simulation constants
# =====================================================================
EJECTION_FRAC = 0.35   # fraction of each cardiac cycle spent ejecting
DT = 0.004             # integration step, seconds
N_CYCLES = 18          # simulate this many beats...
DISCARD_CYCLES = 8     # ...and discard the first several (startup transient)
P_INITIAL = 80.0       # initial pressure guess (mmHg); washed out by discard

# Physiologically plausible outcome bounds -- used for rejection sampling
# so that individually-realistic parameters that combine into impossible
# outcomes are never accepted as training data.
PLAUSIBLE_SBP = (60.0, 220.0)
PLAUSIBLE_DBP = (30.0, 140.0)


def inflow_waveform(R, C, HR, SV):
    """Full time grid, inflow Q(t), and period for one (R, C, HR, SV)."""
    period = 60.0 / HR
    dur = EJECTION_FRAC * period
    # Peak flow derived from stroke volume: the area under a half-sine pulse
    # of duration `dur` equals SV when peak = SV * pi / (2 * dur).
    peak_flow = SV * np.pi / (2.0 * dur)

    total_time = N_CYCLES * period
    n_steps = int(total_time / DT)
    t = np.linspace(0.0, total_time, n_steps, dtype=np.float32)
    cycle_time = t % period
    Q = np.where(cycle_time < dur, peak_flow * np.sin(np.pi * cycle_time / dur),
                 0.0).astype(np.float32)
    return t, Q, period


def _pressure(t, Q, R, C, period, p0=P_INITIAL):
    """Forward Euler integration of the Windkessel ODE."""
    n = len(t)
    P = np.empty(n, dtype=np.float32)
    P[0] = p0
    for i in range(n - 1):
        P[i + 1] = P[i] + ((Q[i] - P[i] / R) / C) * DT
    discard = int(DISCARD_CYCLES * period / DT)
    return P[discard:]


def simulate_to_trace(R, C, HR, SV):
    """Full steady-state waveform.

    Returns (t_steady, P_steady, Q_steady, period) with the startup
    transient removed.  Used by deployment to drive the dashboard /
    forward simulation from a predicted theta.
    """
    t, Q, period = inflow_waveform(R, C, HR, SV)
    discard = int(DISCARD_CYCLES * period / DT)
    P_steady = _pressure(t, Q, R, C, period)
    return t[discard:] - t[discard], P_steady, Q[discard:], period


def simulate(R, C, HR, SV):
    """Bridge variables [SBP, DBP, MAP, PulsePressure] from one theta.

    Identical output contract to the original Step-1 `simulate_one`, kept
    as the single canonical implementation.
    """
    t, Q, period = inflow_waveform(R, C, HR, SV)
    P_steady = _pressure(t, Q, R, C, period)
    sbp = float(np.max(P_steady))
    dbp = float(np.min(P_steady))
    map_ = (sbp + 2 * dbp) / 3.0
    pp = sbp - dbp
    return np.array([sbp, dbp, map_, pp], dtype=np.float32)


def is_plausible(x_bar, sbp_range=PLAUSIBLE_SBP, dbp_range=PLAUSIBLE_DBP):
    """True if bridge variables are inside real human bounds."""
    sbp, dbp = float(x_bar[0]), float(x_bar[1])
    return (sbp_range[0] <= sbp <= sbp_range[1] and
            dbp_range[0] <= dbp <= dbp_range[1])


if __name__ == "__main__":
    demo = simulate(1.0, 1.2, 75.0, 80.0)
    print("simulate(1.0, 1.2, 75, 80) ->", np.round(demo, 1),
          "mmHg  [SBP, DBP, MAP, PP]")