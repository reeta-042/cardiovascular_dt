"""Differentiable Windkessel (MindSpore, CPU, PYNATIVE mode).

Mathematically the SAME two-element model as
physiology.numerical_windkessel: identical constants, identical float32
forward-Euler integration, identical bridge-variable extraction. The only
differences are that theta carries gradients and that the ejection-window
mask is treated as a constant (straight-through): the on/off timing of the
inflow pulse is piecewise-constant in theta, so the gradient flows through
the sine amplitude/duration and the pressure recursion, not through the
mask itself.

Division of labor (build plan section 10):

    numerical simulate()      -- production inference, reports, reference
    differentiable simulate() -- training, gradient-based prior-aware learning

NEVER replace the numerical solver with this module. The consistency tests
in tests/physiology/test_differentiable_consistency.py pin the two together.
"""

from __future__ import annotations

import numpy as np

import mindspore as ms
from mindspore import Tensor, ops

import physiology.numerical_windkessel as _nw

ms.set_context(mode=ms.PYNATIVE_MODE)


def _to_tensor(x) -> Tensor:
    return Tensor([float(x)], ms.float32)


def _simulate_tensors(R: Tensor, C: Tensor, HR: Tensor, SV: Tensor) -> Tensor:
    """Forward-Euler Windkessel on float32 Tensors (gradients flow)."""
    period = 60.0 / HR
    dur = _nw.EJECTION_FRAC * period
    peak_flow = SV * np.pi / (2.0 * dur)

    # Time grid is a constant of the scheme (identical to the numerical
    # solver's np.linspace). The phase within each beat, t mod period, is
    # computed on-tensor with a straight-through floor: away from beat
    # boundaries d(cycle)/d(period) = -floor(t/period), which is exact for
    # the discrete simulator. The ejection mask is detached (on/off timing
    # is piecewise-constant in theta and carries no gradient).
    total_time = float(_nw.N_CYCLES * period)
    n_steps = int(total_time / _nw.DT)
    t = np.linspace(0.0, total_time, n_steps, dtype=np.float32)
    t_t = Tensor(t, ms.float32)
    cycle_t = t_t - ops.floor(t_t / period) * period
    mask_t = Tensor((cycle_t.asnumpy() < float(dur)).astype(np.float32),
                    ms.float32)

    q = mask_t * peak_flow * ops.sin(Tensor(np.pi, ms.float32) * cycle_t / dur)

    # Forward Euler, float32, identical update order to the numerical solver.
    # Everything stays shape-(1,) so concat/grad shapes stay uniform.
    p = Tensor([_nw.P_INITIAL], ms.float32)
    trace = [p]
    for i in range(n_steps - 1):
        p = p + ((q[i:i + 1] - p / R) / C) * _nw.DT
        trace.append(p)
    p_full = ops.concat(trace)

    discard = int(_nw.DISCARD_CYCLES * float(period) / _nw.DT)
    p_steady = p_full[discard:]
    sbp = ops.expand_dims(ops.reduce_max(p_steady), 0)
    dbp = ops.expand_dims(ops.reduce_min(p_steady), 0)
    map_ = (sbp + 2.0 * dbp) / 3.0
    pp = sbp - dbp
    return ops.concat((sbp, dbp, map_, pp))


def differentiable_simulate(R, C, HR, SV) -> np.ndarray:
    """theta -> [SBP, DBP, MAP, PP] with the numerical solver's contract,
    computed on gradient-carrying Tensors. Accepts floats or Tensors."""
    x_bar = _simulate_tensors(_to_tensor(R), _to_tensor(C),
                              _to_tensor(HR), _to_tensor(SV))
    return np.asarray(x_bar.asnumpy(), dtype=np.float32).ravel()


def differentiable_simulate_with_grad(R, C, HR, SV):
    """Returns (x_bar ndarray, grad ndarray of d sum(x_bar)/d theta).

    Gradients are checked against finite differences of the NUMERICAL
    solver in the consistency tests -- the two implementations must agree
    in value AND in slope, or training would descend a different physics
    than production simulates.
    """
    r_t, c_t, hr_t, sv_t = (_to_tensor(R), _to_tensor(C),
                            _to_tensor(HR), _to_tensor(SV))

    def objective(r, c, hr, sv):
        return ops.reduce_sum(_simulate_tensors(r, c, hr, sv))

    grad_fn = ops.value_and_grad(objective, grad_position=(0, 1, 2, 3))
    value, grads = grad_fn(r_t, c_t, hr_t, sv_t)
    x_bar = np.asarray(value.asnumpy(), dtype=np.float32).ravel()
    grad = np.array([float(g.asnumpy().ravel()[0]) for g in grads],
                    dtype=np.float32)
    return x_bar, grad


def finite_difference_grad(R, C, HR, SV, h: float = 1e-3) -> np.ndarray:
    """Finite-difference gradient of the NUMERICAL solver (reference).

    Central differences in the interior, one-sided at the physiological box
    edges, so the reference never asks the production solver for an
    out-of-box theta (which it now rejects).
    """
    theta = np.array([R, C, HR, SV], dtype=np.float64)
    bounds = (_nw.R_RANGE, _nw.C_RANGE, _nw.HR_RANGE, _nw.SV_RANGE)
    grad = np.zeros(4)
    for i in range(4):
        lo, hi = bounds[i]
        up, dn = theta.copy(), theta.copy()
        up[i] = min(theta[i] + h, hi)
        dn[i] = max(theta[i] - h, lo)
        step = float(up[i] - dn[i])
        if step <= 0.0:
            grad[i] = 0.0
            continue
        f_up = np.asarray(_nw.simulate(*up), dtype=np.float64)
        f_dn = np.asarray(_nw.simulate(*dn), dtype=np.float64)
        grad[i] = float(np.sum((f_up - f_dn) / step))
    return grad
