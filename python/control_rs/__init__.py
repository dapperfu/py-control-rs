"""Drop-in replacement for python-control backed by the Rust crate control-rs.

    import control_rs as ct     # instead of: import control as ct

Every public name of ``control`` is available here. The functions listed in
``RUST_FUNCTIONS`` run their numeric core in Rust when the call is one the
native layer handles (state-space system, numeric ``dt``, default method
options); any other call, and any call the Rust side rejects, runs in
python-control unchanged. Results are always python-control objects.
"""

from __future__ import annotations

import functools
import os
import warnings

import numpy as np

import control as _ct
from control import *  # noqa: F401,F403  (re-export the full python-control API)
from control import StateSpace, TransferFunction, TimeResponseData, FrequencyResponseData

from . import _native

__version__ = _native.__version__
__control_version__ = _ct.__version__

_enabled = os.environ.get("CONTROL_RS_DISABLE", "") != "1"
_warn_fallback = os.environ.get("CONTROL_RS_WARN_FALLBACK", "") == "1"
_stats: dict[str, dict[str, int]] = {}


def __getattr__(name):
    """Anything not defined here (submodules, private helpers) comes from ``control``."""
    return getattr(_ct, name)


class _Fallback(Exception):
    """Raised by a Rust path to hand the call to python-control."""


def use_rust(enabled: bool = True) -> None:
    """Turn Rust routing on or off for this process (off = pure python-control)."""
    global _enabled
    _enabled = bool(enabled)


def backend_stats(reset: bool = False) -> dict[str, dict[str, int]]:
    """Per-function counts of calls served by ``rust`` and by ``python`` fallback."""
    out = {k: dict(v) for k, v in _stats.items()}
    if reset:
        _stats.clear()
    return out


def _count(name: str, backend: str) -> None:
    _stats.setdefault(name, {"rust": 0, "python": 0})[backend] += 1


# Purpose: Route one python-control function to a Rust implementation, with python-control as the fallback.
# Rationale: Policy (when Rust is used) lives here; the native module only computes. Falling back on any
#   Rust error keeps python-control's exception types and messages, so callers see identical errors.
# Assumptions: The Rust path either returns a python-control-compatible result or raises.
# Constraints: Interrupts and exits are never swallowed; a Rust panic (BaseException) is treated as a fallback.
# Reference: plans/20261219_161803_pyo3-bindings-for-control-rs.md
def _routed(pyfunc):
    def decorate(rustfunc):
        name = pyfunc.__name__

        @functools.wraps(pyfunc)
        def wrapper(*args, **kwargs):
            if _enabled:
                try:
                    result = rustfunc(*args, **kwargs)
                    _count(name, "rust")
                    return result
                except (KeyboardInterrupt, SystemExit):
                    raise
                except BaseException as exc:  # noqa: BLE001  (includes pyo3 PanicException)
                    if _warn_fallback and not isinstance(exc, _Fallback):
                        warnings.warn(f"control_rs.{name}: Rust path failed ({exc!r}); "
                                      "using python-control", RuntimeWarning, stacklevel=2)
            _count(name, "python")
            return pyfunc(*args, **kwargs)

        wrapper.__wrapped_python__ = pyfunc
        wrapper.__wrapped_rust__ = rustfunc
        return wrapper

    return decorate


# ---------------------------------------------------------------------------
# argument helpers
# ---------------------------------------------------------------------------

def _m(x) -> np.ndarray:
    return np.ascontiguousarray(np.array(x, dtype=float, ndmin=2))


def _opt(x):
    return None if x is None else _m(x)


def _require(cond: bool) -> None:
    if not cond:
        raise _Fallback


def _dt(sys) -> float:
    dt = sys.dt
    _require(dt is not True and not isinstance(dt, np.bool_))
    if dt is None or dt == 0:
        return 0.0
    return float(dt)


def _ss_args(sys):
    _require(type(sys) is StateSpace and sys.nstates > 0)
    return _m(sys.A), _m(sys.B), _m(sys.C), _m(sys.D), _dt(sys)


def _poles(p):
    p = np.atleast_1d(np.asarray(p, dtype=complex)).ravel()
    return np.ascontiguousarray(p.real), np.ascontiguousarray(p.imag)


def _converted_name(sys, suffix_key: str, keep_generic: bool = False):
    if sys._generic_name_check() and not keep_generic:
        return None
    d = _ct.config.defaults
    return (d[f"iosys.{suffix_key}_system_name_prefix"] + sys.name
            + d[f"iosys.{suffix_key}_system_name_suffix"])


# Purpose: Rust-backed overrides of the python-control functions with a native kernel.
# Rationale: Each keeps the python-control signature and builds the same result object, so code written
#   for `import control as ct` runs unchanged under `import control_rs as ct`.
# Constraints: Only state-space, numeric-dt, default-method calls are routed; everything else falls back.
# Reference: plans/20261219_161803_pyo3-bindings-for-control-rs.md

# ---------------------------------------------------------------------------
# matrix equations
# ---------------------------------------------------------------------------

@_routed(_ct.lyap)
def lyap(A, Q, C=None, E=None, method=None):
    _require(method is None)
    return _native.lyap(_m(A), _m(Q), _opt(C), _opt(E))


@_routed(_ct.dlyap)
def dlyap(A, Q, C=None, E=None, method=None):
    _require(method is None)
    return _native.dlyap(_m(A), _m(Q), _opt(C), _opt(E))


@_routed(_ct.care)
def care(A, B, Q, R=None, S=None, E=None, stabilizing=True, method=None, **kwargs):
    # Purpose: Leave anti-stabilizing solutions to python-control.
    # Rationale: python-control raises ControlArgument for stabilizing=False without slycot.
    _require(method is None and not kwargs and stabilizing)
    return _native.care(_m(A), _m(B), _m(Q), _opt(R), _opt(S), _opt(E), bool(stabilizing))


@_routed(_ct.dare)
def dare(A, B, Q, R, S=None, E=None, stabilizing=True, method=None, **kwargs):
    _require(method is None and not kwargs)
    return _native.dare(_m(A), _m(B), _m(Q), _m(R), _opt(S), _opt(E), bool(stabilizing))


# ---------------------------------------------------------------------------
# state feedback
# ---------------------------------------------------------------------------

def _lqr_args(args, kwargs):
    _require(kwargs.pop("method", None) is None)
    ia = kwargs.pop("integral_action", None)
    _require(not kwargs and len(args) >= 3)
    if isinstance(args[0], StateSpace):
        A, B, rest = args[0].A, args[0].B, args[1:]
    else:
        _require(not isinstance(args[0], _ct.LTI))
        A, B, rest = args[0], args[1], args[2:]
    _require(len(rest) in (2, 3))
    N = rest[2] if len(rest) == 3 else None
    _require(ia is None or isinstance(ia, np.ndarray))
    return _m(A), _m(B), _m(rest[0]), _m(rest[1]), _opt(N), _opt(ia)


@_routed(_ct.lqr)
def lqr(*args, **kwargs):
    _require(not (isinstance(args[0], _ct.LTI) and _ct.isdtime(args[0], strict=True)))
    K, S, E = _native.lqr(*_lqr_args(args, dict(kwargs)))
    return K, S, E


@_routed(_ct.dlqr)
def dlqr(*args, **kwargs):
    _require(not (isinstance(args[0], _ct.LTI) and _ct.isctime(args[0], strict=True)))
    K, S, E = _native.dlqr(*_lqr_args(args, dict(kwargs)))
    return K, S, E


@_routed(_ct.place)
def place(A, B, p):
    return _native.place(_m(A), _m(B), *_poles(p))


@_routed(_ct.acker)
def acker(A, B, poles):
    # python-control returns the single-input Ackermann gain as a 1-D array.
    return _native.acker(_m(A), _m(B), *_poles(poles))[0]


place_acker = _routed(_ct.place_acker)(acker.__wrapped_rust__)


@_routed(_ct.ctrb)
def ctrb(A, B, t=None):
    return _native.ctrb(_m(A), _m(B), None if t is None else int(t))


@_routed(_ct.obsv)
def obsv(A, C, t=None):
    return _native.obsv(_m(A), _m(C), None if t is None else int(t))


# ---------------------------------------------------------------------------
# LTI properties
# ---------------------------------------------------------------------------

@_routed(_ct.poles)
def poles(sys):
    return _native.ss_poles(*_ss_args(sys))


@_routed(_ct.zeros)
def zeros(sys):
    return _native.ss_zeros(*_ss_args(sys))


@_routed(_ct.dcgain)
def dcgain(sys):
    g = _native.ss_dcgain(*_ss_args(sys))
    return g[0, 0] if sys.issiso() else g


@_routed(_ct.hankel_singular_values)
def hankel_singular_values(sys):
    a, b, c, d, dt = _ss_args(sys)
    _require(dt == 0.0)
    return _native.hankel_singular_values(a, b, c, d)


hsvd = hankel_singular_values

# ---------------------------------------------------------------------------
# conversions and sampling
# ---------------------------------------------------------------------------

@_routed(_ct.ss2tf)
def ss2tf(*args, **kwargs):
    _require(len(args) == 1 and not kwargs)
    sys = args[0]
    num, den = _native.ss2tf(*_ss_args(sys))
    return TransferFunction(num, den, sys.dt, inputs=sys.input_labels,
                            outputs=sys.output_labels, name=_converted_name(sys, "converted"))


@_routed(_ct.tf2ss)
def tf2ss(*args, **kwargs):
    _require(len(args) == 1 and not kwargs)
    sys = args[0]
    _require(type(sys) is TransferFunction and sys.issiso())
    num = [[np.asarray(sys.num_array[0, 0], dtype=float).tolist()]]
    den = [[np.asarray(sys.den_array[0, 0], dtype=float).tolist()]]
    a, b, c, d = _native.tf2ss(num, den, _dt(sys))
    return StateSpace(a, b, c, d, sys.dt, inputs=sys.input_labels,
                      outputs=sys.output_labels, name=_converted_name(sys, "converted"))


_SAMPLE_METHODS = {"zoh", "foh", "bilinear", "tustin", "gbt", "euler", "backward_diff"}


@_routed(_ct.sample_system)
def sample_system(sysc, Ts, method="zoh", alpha=None, prewarp_frequency=None,
                  name=None, copy_names=True, **kwargs):
    _require(method in _SAMPLE_METHODS and not kwargs and _ct.isctime(sysc, strict=True))
    a, b, c, d, _ = _ss_args(sysc)
    _require(np.isscalar(Ts) and Ts > 0)
    # Purpose: Keep python-control's warning when prewarp_frequency is ignored.
    # Rationale: Same condition as StateSpace.sample, so callers see the same warning.
    if prewarp_frequency is not None and not (
            method in ("bilinear", "tustin") or (method == "gbt" and alpha == 0.5)):
        warnings.warn("prewarp_frequency ignored: incompatible conversion", stacklevel=2)
        prewarp_frequency = None
    ad, bd, cd, dd = _native.c2d(a, b, c, d, float(Ts), method, alpha, prewarp_frequency)
    if name is None and copy_names:
        name = _converted_name(sysc, "sampled", keep_generic=True)
    labels = dict(inputs=sysc.input_labels, outputs=sysc.output_labels,
                  states=sysc.state_labels) if copy_names else {}
    return StateSpace(ad, bd, cd, dd, Ts, name=name, **labels)


c2d = sample_system

# ---------------------------------------------------------------------------
# time responses
# ---------------------------------------------------------------------------

def _time_vector(sys, timepts, timepts_num, is_step):
    if timepts is None or np.asarray(timepts).size == 1:
        timepts = _ct.timeresp._default_time_vector(sys, N=timepts_num, tfinal=timepts,
                                                    is_step=is_step)
    return np.ascontiguousarray(np.atleast_1d(timepts).reshape(-1), dtype=float)


def _multi_trace(kind, sysdata, timepts, input_indices, output_indices, timepts_num,
                 transpose, return_states, squeeze, initial_state, kwargs):
    _require(not kwargs and input_indices is None and output_indices is None)
    sys = sysdata
    a, b, c, d, dt = _ss_args(sys)
    T = _time_vector(sys, timepts, timepts_num, kind == "step")
    if kind == "step":
        x0 = np.broadcast_to(np.asarray(initial_state, dtype=float), (sys.nstates,))
        t, y, x, u = _native.step_response(a, b, c, d, dt, T, np.ascontiguousarray(x0))
    else:
        # Purpose: Keep python-control's direct-feedthrough warning for impulse responses.
        if np.any(sys.D != 0) and _ct.isctime(sys):
            warnings.warn("System has direct feedthrough: `D != 0`. The "
                          "infinite impulse at `t=0` does not appear in the "
                          "output.\n"
                          "Results may be meaningless!", stacklevel=3)
        t, y, x, u = _native.impulse_response(a, b, c, d, dt, T)
    return TimeResponseData(
        t, y, x, u, issiso=sys.issiso(), output_labels=sys.output_labels,
        input_labels=sys.input_labels, state_labels=sys.state_labels,
        title=f"{kind.capitalize()} response for " + sys.name, transpose=transpose,
        return_x=return_states, squeeze=squeeze, sysname=sys.name, params=None,
        trace_labels=[f"From {lbl}" for lbl in sys.input_labels],
        trace_types=[kind] * sys.ninputs, plot_inputs=False)


@_routed(_ct.step_response)
def step_response(sysdata, timepts=None, initial_state=0., input_indices=None,
                  output_indices=None, timepts_num=None, transpose=False,
                  return_states=False, squeeze=None, params=None, **kwargs):
    _require(params is None)
    return _multi_trace("step", sysdata, timepts, input_indices, output_indices, timepts_num,
                        transpose, return_states, squeeze, initial_state, kwargs)


@_routed(_ct.impulse_response)
def impulse_response(sysdata, timepts=None, input_indices=None, output_indices=None,
                     timepts_num=None, transpose=False, return_states=False, squeeze=None,
                     **kwargs):
    return _multi_trace("impulse", sysdata, timepts, input_indices, output_indices,
                        timepts_num, transpose, return_states, squeeze, 0., kwargs)


@_routed(_ct.forced_response)
def forced_response(sysdata, timepts=None, inputs=0., initial_state=0., transpose=False,
                    params=None, interpolate=False, return_states=None, squeeze=None,
                    **kwargs):
    _require(not kwargs and params is None and not interpolate and not transpose)
    _require(timepts is not None)
    sys = sysdata
    a, b, c, d, dt = _ss_args(sys)
    T = np.ascontiguousarray(np.atleast_1d(np.asarray(timepts, dtype=float)))
    _require(T.ndim == 1 and T.size > 1)
    U = np.asarray(inputs, dtype=float)
    if U.ndim == 0:
        U = np.full((sys.ninputs, T.size), float(U))
    elif U.ndim == 1:
        _require(sys.ninputs == 1)
        U = U.reshape(1, -1)
    _require(U.shape == (sys.ninputs, T.size))
    U = np.ascontiguousarray(U)
    x0 = np.ascontiguousarray(
        np.broadcast_to(np.asarray(initial_state, dtype=float), (sys.nstates,)))
    t, y, x = _native.forced_response(a, b, c, d, dt, T, U, x0)
    if return_states is None:
        return_states = _ct.config.defaults["forced_response.return_x"]
    return TimeResponseData(
        t, y, x, U, params=params, issiso=sys.issiso(),
        output_labels=sys.output_labels, input_labels=sys.input_labels,
        state_labels=sys.state_labels, sysname=sys.name, plot_inputs=True,
        title="Forced response for " + sys.name, trace_types=["forced"],
        transpose=transpose, return_x=return_states, squeeze=squeeze)


# ---------------------------------------------------------------------------
# frequency response
# ---------------------------------------------------------------------------

@_routed(_ct.frequency_response)
def frequency_response(sysdata, omega=None, omega_limits=None, omega_num=None, Hz=None,
                       squeeze=None):
    sys = sysdata
    a, b, c, d, dt = _ss_args(sys)
    # Purpose: Pick frequencies exactly as python-control does.
    # Rationale: A two-element list for omega means limits there, and omega_limits must be honoured.
    omega_num = _ct.config._get_param("freqplot", "number_of_samples", omega_num)
    w, given = _ct.freqplot._determine_omega_vector([sys], omega, omega_limits, omega_num, Hz=Hz)
    if dt > 0 and not given:
        w = w[w < np.pi / dt]
    w = np.ascontiguousarray(np.sort(np.asarray(w, dtype=float).ravel()))
    if dt > 0 and np.any(w * dt > np.pi):
        warnings.warn("__call__: evaluation above Nyquist frequency", stacklevel=2)
    fresp = _native.frequency_response(a, b, c, d, dt, w)
    return FrequencyResponseData(
        fresp, w, return_magphase=True, squeeze=squeeze, dt=sys.dt, sysname=sys.name,
        inputs=sys.input_labels, outputs=sys.output_labels, plot_type="bode")


freqresp = _ct.freqresp

RUST_FUNCTIONS = (
    "lyap", "dlyap", "care", "dare", "lqr", "dlqr", "place", "acker", "place_acker",
    "ctrb", "obsv", "poles", "zeros", "dcgain", "hankel_singular_values", "hsvd", "ss2tf",
    "tf2ss", "sample_system", "c2d", "step_response", "impulse_response", "forced_response",
    "frequency_response",
)

__all__ = sorted({n for n in dir(_ct) if not n.startswith("_")}
                 | set(RUST_FUNCTIONS) | {"use_rust", "backend_stats", "RUST_FUNCTIONS"})
