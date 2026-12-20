"""MATLAB-compatible names, backed by control_rs.

    from control_rs.matlab import *     # instead of: from control.matlab import *

Every public name of ``control.matlab`` is available here. Names that
``control.matlab`` takes straight from ``control`` are replaced by their
Rust-routed ``control_rs`` versions, and ``step``, ``impulse`` and ``lsim``
call the routed time-response functions.
"""

from __future__ import annotations

import functools

import numpy as np

import control as _ct
import control.matlab as _ml
from control.matlab import *  # noqa: F401,F403  (re-export the full control.matlab API)

import control_rs as _cr


def __getattr__(name):
    """Anything not defined here comes from ``control.matlab``."""
    return getattr(_ml, name)


# Purpose: Swap control.matlab's aliases of control functions for the Rust-routed ones.
# Rationale: control.matlab re-exports most functions from control unchanged; only those identical
#   objects are swapped, so MATLAB-specific wrappers (e.g. dcgain(num, den)) keep their signatures.
_ROUTED = tuple(n for n in _cr.RUST_FUNCTIONS
                if n in vars(_ml) and getattr(_ml, n) is getattr(_ct, n, None))
globals().update({n: getattr(_cr, n) for n in _ROUTED})


def _indices(sys, input, output):
    # MATLAB's default input=0 means "the only input" for a single-input system; passing None
    # there lets the call take the Rust path, which handles whole-system responses.
    if output is None and input == 0 and sys.ninputs == 1:
        return None, None
    return input, output


@functools.wraps(_ml.step)
def step(sys, T=None, input=0, output=None, return_x=False):
    i, o = _indices(sys, input, output)
    out = _cr.step_response(sys, T, input_indices=i, output_indices=o,
                            transpose=True, return_states=return_x)
    return (out[1], out[0], out[2]) if return_x else (out[1], out[0])


@functools.wraps(_ml.impulse)
def impulse(sys, T=None, input=0, output=None, return_x=False):
    i, o = _indices(sys, input, output)
    out = _cr.impulse_response(sys, T, input_indices=i, output_indices=o,
                               transpose=True, return_states=return_x)
    return (out[1], out[0], out[2]) if return_x else (out[1], out[0])


@functools.wraps(_ml.lsim)
def lsim(sys, U=0., T=None, X0=0.):
    # The routed forced_response serves only transpose=False, so transpose here.
    U = np.asarray(U, dtype=float)
    t, y, x = _cr.forced_response(sys, T, U.T if U.ndim == 2 else U, X0, return_states=True)
    return y.T, t, x.T


__all__ = sorted({n for n in dir(_ml) if not n.startswith("_")}
                 | set(_ROUTED) | {"step", "impulse", "lsim"})
