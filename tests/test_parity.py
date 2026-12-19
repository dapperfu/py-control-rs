"""Parity of control_rs (Rust routed) against python-control on the same inputs."""

import numpy as np
import pytest

import control as ct
import control_rs as cr

RTOL, ATOL = 1e-8, 1e-10

A = np.array([[0.0, 1.0], [-2.0, -3.0]])
B = np.array([[0.0], [1.0]])
C = np.array([[1.0, 0.0]])
Ad = 0.1 * A + np.eye(2) * 0.5


def close(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if np.iscomplexobj(x) or np.iscomplexobj(y):
        # Eigenvalue sets: order is solver-defined, so match each value to its nearest partner.
        x, y = x.ravel(), y.ravel()
        assert x.size == y.size
        if x.size:
            dist = np.abs(x[:, None] - y[None, :])
            assert np.all(dist.min(axis=1) <= ATOL + RTOL * np.abs(x)), (x, y)
        return
    np.testing.assert_allclose(x, y, rtol=RTOL, atol=ATOL)


def routed(name):
    """Assert the last call of `name` was served by Rust."""
    stats = cr.backend_stats(reset=True)
    assert stats.get(name, {}).get("rust", 0) >= 1, stats


@pytest.fixture(autouse=True)
def _reset():
    cr.backend_stats(reset=True)


@pytest.fixture(params=[2, 5, 8])
def stable(request):
    np.random.seed(request.param)
    return ct.rss(request.param, 2, 2, strictly_proper=False)


def test_namespace_is_superset():
    missing = [n for n in dir(ct) if not n.startswith("_") and not hasattr(cr, n)]
    assert missing == []
    assert cr.StateSpace is ct.StateSpace


@pytest.mark.parametrize("name,args", [
    ("lyap", (A, np.eye(2))),
    ("dlyap", (Ad, np.eye(2))),
    ("care", (A, B, np.eye(2))),
    ("dare", (Ad, B, np.eye(2), np.eye(1))),
    ("lqr", (A, B, np.diag([10.0, 1.0]), 1)),
    ("dlqr", (Ad, B, np.eye(2), 1)),
    ("place", (A, B, [-1.0, -4.0])),
    ("acker", (A, B, [-1.0, -4.0])),
    ("ctrb", (A, B)),
    ("obsv", (A, C)),
])
def test_matrix_functions(name, args):
    r1, r2 = getattr(ct, name)(*args), getattr(cr, name)(*args)
    stats = cr.backend_stats()
    assert sum(v["rust"] for v in stats.values()) == 1, stats
    for x, y in zip(r1 if isinstance(r1, tuple) else (r1,), r2 if isinstance(r2, tuple) else (r2,)):
        close(x, y)


def test_lqr_statespace_argument():
    sys = ct.ss(A, B, C, 0)
    for x, y in zip(ct.lqr(sys, np.eye(2), 1), cr.lqr(sys, np.eye(2), 1)):
        close(x, y)
    routed("lqr")


def test_poles_zeros_dcgain(stable):
    close(ct.poles(stable), cr.poles(stable))
    routed("poles")
    close(ct.dcgain(stable), cr.dcgain(stable))
    routed("dcgain")
    # python-control's non-slycot zeros can report numerically infinite zeros; control-rs drops them.
    z1 = ct.zeros(stable)
    close(z1[np.abs(z1) < 1e12], cr.zeros(stable))
    routed("zeros")


def test_ss2tf_tf2ss_roundtrip():
    sys = ct.ss(A, B, C, 0)
    g1, g2 = ct.ss2tf(sys), cr.ss2tf(sys)
    routed("ss2tf")
    close(ct.frequency_response(g1, [0.1, 1, 10]).fresp, ct.frequency_response(g2, [0.1, 1, 10]).fresp)
    tf = ct.tf([1.0, 2.0], [1.0, 3.0, 2.0, 1.0])
    s1, s2 = ct.tf2ss(tf), cr.tf2ss(tf)
    routed("tf2ss")
    close(ct.step_response(s1, 5).y, ct.step_response(s2, 5).y)


@pytest.mark.parametrize("method", ["zoh", "foh", "tustin", "euler", "backward_diff"])
def test_sample_system(method):
    sys = ct.ss(A, B, C, 0)
    d1, d2 = ct.sample_system(sys, 0.1, method), cr.sample_system(sys, 0.1, method)
    routed("sample_system")
    assert d1.dt == d2.dt and d1.name == d2.name
    close(ct.step_response(d1, 3).y, ct.step_response(d2, 3).y)


def test_step_impulse(stable):
    for name in ("step_response", "impulse_response"):
        r1, r2 = getattr(ct, name)(stable), getattr(cr, name)(stable)
        routed(name)
        close(r1.t, r2.t)
        close(r1.y, r2.y)
        close(r1.x, r2.x)
        assert r1.title == r2.title


def test_step_discrete():
    sys = ct.c2d(ct.ss(A, B, C, 0), 0.05)
    r1, r2 = ct.step_response(sys), cr.step_response(sys)
    routed("step_response")
    close(r1.t, r2.t)
    close(r1.y, r2.y)


def test_forced_response(stable):
    T = np.linspace(0, 5, 201)
    U = np.vstack([np.sin(T), np.cos(2 * T)])
    x0 = np.ones(stable.nstates)
    r1, r2 = ct.forced_response(stable, T, U, x0), cr.forced_response(stable, T, U, x0)
    routed("forced_response")
    close(r1.y, r2.y)
    close(r1.x, r2.x)


def test_frequency_response(stable):
    f1, f2 = ct.frequency_response(stable), cr.frequency_response(stable)
    routed("frequency_response")
    close(f1.omega, f2.omega)
    close(f1.frdata, f2.frdata)


def test_unsupported_call_falls_back():
    tf = ct.tf([1.0], [1.0, 1.0])
    r = cr.step_response(tf)
    assert cr.backend_stats()["step_response"] == {"rust": 0, "python": 1}
    close(r.y, ct.step_response(tf).y)


def test_errors_match_python_control():
    with pytest.raises(ValueError):
        cr.lyap(np.eye(2), np.ones((3, 3)))


def test_use_rust_toggle():
    cr.use_rust(False)
    try:
        cr.poles(ct.ss(A, B, C, 0))
        assert cr.backend_stats()["poles"] == {"rust": 0, "python": 1}
    finally:
        cr.use_rust(True)
