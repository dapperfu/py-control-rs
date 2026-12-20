"""control_rs.matlab matches control.matlab and routes to Rust."""

import numpy as np
import pytest

import control.matlab as ml
import control_rs as cr
import control_rs.matlab as cm


def test_namespace_is_superset():
    missing = [n for n in dir(ml) if not n.startswith("_") and not hasattr(cm, n)]
    assert missing == []
    assert cm.lqr is cr.lqr
    assert cm.dcgain is ml.dcgain  # MATLAB-specific signature kept


def test_star_import():
    ns = {}
    exec("from control_rs.matlab import *", ns)
    assert ns["step"] is cm.step and ns["ss"] is ml.ss


@pytest.mark.parametrize("ninputs", [1, 2])
def test_time_responses(ninputs):
    np.random.seed(ninputs)
    G = ml.rss(3, 2, ninputs)
    T = np.linspace(0, 5, 50)
    U = np.sin(T) if ninputs == 1 else np.ones((50, ninputs))
    cr.backend_stats(reset=True)
    for a, b in zip(cm.lsim(G, U, T), ml.lsim(G, U, T)):
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10)
    for f in ("step", "impulse"):
        for a, b in zip(getattr(cm, f)(G, T), getattr(ml, f)(G, T)):
            np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10)
    assert cr.backend_stats()["forced_response"]["rust"] == 1
