//! Purpose: Expose the numeric kernels of control-rs to Python as `control_rs._native`.
//! Rationale: The native layer moves numpy arrays in and out and nothing else; the Python
//! layer decides when a call is routed here and builds python-control result objects.
//! Assumptions: Inputs are already validated 2-D float64 arrays of consistent shape; any
//! remaining shape error is raised by control-rs and mapped to a Python exception.
//! Constraints: `dt` is a float: 0 for continuous time, > 0 for a sampling period.
//! Reference: plans/20261219_161803_pyo3-bindings-for-control-rs.md

use control_rs::dtime::{SampleSystemOptions, sample_system};
use control_rs::error::Error;
use control_rs::iosys::{IoOptions, Timebase};
use control_rs::linalg::{Mat, c64};
use control_rs::lti::{Lti, System};
use control_rs::mateqn::{MateqnOptions, RiccatiOptions};
use control_rs::statefbk::LqrOptions;
use control_rs::statesp::StateSpace;
use control_rs::timeresp::{ArrayArg, ForcedResponseOptions, StepResponseOptions};
use control_rs::xferfcn::TransferFunction;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2,
};
use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::prelude::*;

type Arr2<'py> = PyReadonlyArray2<'py, f64>;
type Out2<'py> = Bound<'py, PyArray2<f64>>;

fn err(e: Error) -> PyErr {
    let msg = e.to_string();
    match e {
        Error::Type(_) => PyTypeError::new_err(msg),
        Error::NotImplemented(_) | Error::MimoNotImplemented(_) => {
            PyNotImplementedError::new_err(msg)
        }
        _ => PyValueError::new_err(msg),
    }
}

fn to_mat(a: &Arr2) -> Mat<f64> {
    let v = a.as_array();
    Mat::from_fn(v.nrows(), v.ncols(), |i, j| v[[i, j]])
}

fn opt_mat(a: &Option<Arr2>) -> Option<Mat<f64>> {
    a.as_ref().map(to_mat)
}

fn from_mat<'py>(py: Python<'py>, m: &Mat<f64>) -> Out2<'py> {
    let (r, c) = (m.nrows(), m.ncols());
    let data: Vec<f64> = (0..r).flat_map(|i| (0..c).map(move |j| m[(i, j)])).collect();
    data.into_pyarray(py).reshape([r, c]).expect("row-major reshape")
}

fn from_cvec<'py>(py: Python<'py>, v: Vec<c64>) -> Bound<'py, PyArray1<num_complex::Complex64>> {
    v.into_iter()
        .map(|z| num_complex::Complex64::new(z.re, z.im))
        .collect::<Vec<_>>()
        .into_pyarray(py)
}

fn timebase(dt: f64) -> PyResult<Timebase> {
    if dt == 0.0 {
        Ok(Timebase::Continuous)
    } else if dt > 0.0 {
        Ok(Timebase::Discrete(dt))
    } else {
        Err(PyValueError::new_err("dt must be 0 or positive"))
    }
}

fn statespace(a: &Arr2, b: &Arr2, c: &Arr2, d: &Arr2, dt: f64) -> PyResult<StateSpace> {
    control_rs::ss(to_mat(a), to_mat(b), to_mat(c), to_mat(d), &IoOptions::dt(timebase(dt)?))
        .map_err(err)
}

fn abcd<'py>(py: Python<'py>, s: &StateSpace) -> (Out2<'py>, Out2<'py>, Out2<'py>, Out2<'py>) {
    (from_mat(py, &s.a), from_mat(py, &s.b), from_mat(py, &s.c), from_mat(py, &s.d))
}

fn nd3<'py>(py: Python<'py>, shape: &[usize], data: Vec<f64>) -> PyResult<Bound<'py, PyArray3<f64>>> {
    if shape.len() != 3 {
        return Err(PyValueError::new_err(format!("expected a 3-D result, got shape {shape:?}")));
    }
    data.into_pyarray(py).reshape([shape[0], shape[1], shape[2]])
}

fn mateqn_opts() -> MateqnOptions {
    MateqnOptions::default()
}

#[pyfunction]
#[pyo3(signature = (a, q, c=None, e=None))]
fn lyap<'py>(py: Python<'py>, a: Arr2, q: Arr2, c: Option<Arr2>, e: Option<Arr2>) -> PyResult<Out2<'py>> {
    let (c, e) = (opt_mat(&c), opt_mat(&e));
    let x = control_rs::lyap(to_mat(&a).as_ref(), to_mat(&q).as_ref(), c.as_ref().map(|m| m.as_ref()), e.as_ref().map(|m| m.as_ref()), &mateqn_opts()).map_err(err)?;
    Ok(from_mat(py, &x))
}

#[pyfunction]
#[pyo3(signature = (a, q, c=None, e=None))]
fn dlyap<'py>(py: Python<'py>, a: Arr2, q: Arr2, c: Option<Arr2>, e: Option<Arr2>) -> PyResult<Out2<'py>> {
    let (c, e) = (opt_mat(&c), opt_mat(&e));
    let x = control_rs::dlyap(to_mat(&a).as_ref(), to_mat(&q).as_ref(), c.as_ref().map(|m| m.as_ref()), e.as_ref().map(|m| m.as_ref()), &mateqn_opts()).map_err(err)?;
    Ok(from_mat(py, &x))
}

type Ric<'py> = (Out2<'py>, Bound<'py, PyArray1<num_complex::Complex64>>, Out2<'py>);

fn riccati_out<'py>(py: Python<'py>, sol: control_rs::mateqn::RiccatiSolution) -> Ric<'py> {
    let (x, l, g) = sol;
    (from_mat(py, &x), from_cvec(py, l), from_mat(py, &g))
}

#[pyfunction]
#[pyo3(signature = (a, b, q, r=None, s=None, e=None, stabilizing=true))]
#[allow(clippy::too_many_arguments)]
fn care<'py>(py: Python<'py>, a: Arr2, b: Arr2, q: Arr2, r: Option<Arr2>, s: Option<Arr2>, e: Option<Arr2>, stabilizing: bool) -> PyResult<Ric<'py>> {
    let (r, s, e) = (opt_mat(&r), opt_mat(&s), opt_mat(&e));
    let opts = RiccatiOptions { stabilizing, ..Default::default() };
    let sol = control_rs::care(to_mat(&a).as_ref(), to_mat(&b).as_ref(), to_mat(&q).as_ref(), r.as_ref().map(|m| m.as_ref()), s.as_ref().map(|m| m.as_ref()), e.as_ref().map(|m| m.as_ref()), &opts).map_err(err)?;
    Ok(riccati_out(py, sol))
}

#[pyfunction]
#[pyo3(signature = (a, b, q, r, s=None, e=None, stabilizing=true))]
#[allow(clippy::too_many_arguments)]
fn dare<'py>(py: Python<'py>, a: Arr2, b: Arr2, q: Arr2, r: Arr2, s: Option<Arr2>, e: Option<Arr2>, stabilizing: bool) -> PyResult<Ric<'py>> {
    let (s, e) = (opt_mat(&s), opt_mat(&e));
    let opts = RiccatiOptions { stabilizing, ..Default::default() };
    let sol = control_rs::dare(to_mat(&a).as_ref(), to_mat(&b).as_ref(), to_mat(&q).as_ref(), to_mat(&r).as_ref(), s.as_ref().map(|m| m.as_ref()), e.as_ref().map(|m| m.as_ref()), &opts).map_err(err)?;
    Ok(riccati_out(py, sol))
}

type Lqr<'py> = (Out2<'py>, Out2<'py>, Bound<'py, PyArray1<num_complex::Complex64>>);

#[pyfunction]
#[pyo3(signature = (a, b, q, r, n=None, integral_action=None))]
fn lqr<'py>(py: Python<'py>, a: Arr2, b: Arr2, q: Arr2, r: Arr2, n: Option<Arr2>, integral_action: Option<Arr2>) -> PyResult<Lqr<'py>> {
    let n = opt_mat(&n);
    let opts = LqrOptions { integral_action: opt_mat(&integral_action), ..Default::default() };
    let (k, s, e) = control_rs::lqr(to_mat(&a).as_ref(), to_mat(&b).as_ref(), to_mat(&q).as_ref(), to_mat(&r).as_ref(), n.as_ref().map(|m| m.as_ref()), &opts).map_err(err)?;
    Ok((from_mat(py, &k), from_mat(py, &s), from_cvec(py, e)))
}

#[pyfunction]
#[pyo3(signature = (a, b, q, r, n=None, integral_action=None))]
fn dlqr<'py>(py: Python<'py>, a: Arr2, b: Arr2, q: Arr2, r: Arr2, n: Option<Arr2>, integral_action: Option<Arr2>) -> PyResult<Lqr<'py>> {
    let n = opt_mat(&n);
    let opts = LqrOptions { integral_action: opt_mat(&integral_action), ..Default::default() };
    let (k, s, e) = control_rs::dlqr(to_mat(&a).as_ref(), to_mat(&b).as_ref(), to_mat(&q).as_ref(), to_mat(&r).as_ref(), n.as_ref().map(|m| m.as_ref()), &opts).map_err(err)?;
    Ok((from_mat(py, &k), from_mat(py, &s), from_cvec(py, e)))
}

fn poles_in(re: &PyReadonlyArray1<f64>, im: &PyReadonlyArray1<f64>) -> Vec<c64> {
    re.as_array().iter().zip(im.as_array().iter()).map(|(&r, &i)| c64::new(r, i)).collect()
}

#[pyfunction]
fn place<'py>(py: Python<'py>, a: Arr2, b: Arr2, p_re: PyReadonlyArray1<f64>, p_im: PyReadonlyArray1<f64>) -> PyResult<Out2<'py>> {
    let k = control_rs::place(to_mat(&a).as_ref(), to_mat(&b).as_ref(), &poles_in(&p_re, &p_im)).map_err(err)?;
    Ok(from_mat(py, &k))
}

#[pyfunction]
fn acker<'py>(py: Python<'py>, a: Arr2, b: Arr2, p_re: PyReadonlyArray1<f64>, p_im: PyReadonlyArray1<f64>) -> PyResult<Out2<'py>> {
    let k = control_rs::acker(to_mat(&a).as_ref(), to_mat(&b).as_ref(), &poles_in(&p_re, &p_im)).map_err(err)?;
    Ok(from_mat(py, &k))
}

#[pyfunction]
#[pyo3(signature = (a, b, t=None))]
fn ctrb<'py>(py: Python<'py>, a: Arr2, b: Arr2, t: Option<usize>) -> PyResult<Out2<'py>> {
    Ok(from_mat(py, &control_rs::ctrb(to_mat(&a).as_ref(), to_mat(&b).as_ref(), t).map_err(err)?))
}

#[pyfunction]
#[pyo3(signature = (a, c, t=None))]
fn obsv<'py>(py: Python<'py>, a: Arr2, c: Arr2, t: Option<usize>) -> PyResult<Out2<'py>> {
    Ok(from_mat(py, &control_rs::obsv(to_mat(&a).as_ref(), to_mat(&c).as_ref(), t).map_err(err)?))
}

#[pyfunction]
fn ss_poles<'py>(py: Python<'py>, a: Arr2, b: Arr2, c: Arr2, d: Arr2, dt: f64) -> PyResult<Bound<'py, PyArray1<num_complex::Complex64>>> {
    Ok(from_cvec(py, statespace(&a, &b, &c, &d, dt)?.poles().map_err(err)?))
}

#[pyfunction]
fn ss_zeros<'py>(py: Python<'py>, a: Arr2, b: Arr2, c: Arr2, d: Arr2, dt: f64) -> PyResult<Bound<'py, PyArray1<num_complex::Complex64>>> {
    Ok(from_cvec(py, statespace(&a, &b, &c, &d, dt)?.zeros().map_err(err)?))
}

#[pyfunction]
fn ss_dcgain<'py>(py: Python<'py>, a: Arr2, b: Arr2, c: Arr2, d: Arr2, dt: f64) -> PyResult<Out2<'py>> {
    Ok(from_mat(py, &statespace(&a, &b, &c, &d, dt)?.dcgain().map_err(err)?))
}

type PolyList = Vec<Vec<Vec<f64>>>;

/// Returns `(num, den)` as nested lists `[output][input] -> coefficients`, the
/// layout of `TransferFunction.num_list` / `den_list`.
#[pyfunction]
fn ss2tf(a: Arr2, b: Arr2, c: Arr2, d: Arr2, dt: f64) -> PyResult<(PolyList, PolyList)> {
    let tf = TransferFunction::from_ss(&statespace(&a, &b, &c, &d, dt)?).map_err(err)?;
    Ok((tf.num, tf.den))
}

#[pyfunction]
fn tf2ss<'py>(py: Python<'py>, num: PolyList, den: PolyList, dt: f64) -> PyResult<(Out2<'py>, Out2<'py>, Out2<'py>, Out2<'py>)> {
    let tf = TransferFunction::with_options(num, den, &IoOptions::dt(timebase(dt)?)).map_err(err)?;
    let s = StateSpace::from_tf(&tf).map_err(err)?;
    Ok(abcd(py, &s))
}

#[pyfunction]
#[pyo3(signature = (a, b, c, d, ts, method="zoh", alpha=None, prewarp_frequency=None))]
#[allow(clippy::too_many_arguments)]
fn c2d<'py>(py: Python<'py>, a: Arr2, b: Arr2, c: Arr2, d: Arr2, ts: f64, method: &str, alpha: Option<f64>, prewarp_frequency: Option<f64>) -> PyResult<(Out2<'py>, Out2<'py>, Out2<'py>, Out2<'py>)> {
    let sys: System = statespace(&a, &b, &c, &d, 0.0)?.into();
    let opts = SampleSystemOptions { method: method.to_string(), alpha, prewarp_frequency, ..Default::default() };
    let out = sample_system(&sys, ts, &opts).map_err(err)?;
    let s = out.to_ss().map_err(err)?;
    Ok(abcd(py, &s))
}

type Resp<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>);

fn multi_trace<'py>(py: Python<'py>, kind: &str, a: Arr2, b: Arr2, c: Arr2, d: Arr2, dt: f64, t: PyReadonlyArray1<f64>, x0: Option<PyReadonlyArray1<f64>>) -> PyResult<Resp<'py>> {
    let sys: System = statespace(&a, &b, &c, &d, dt)?.into();
    let mut opts = StepResponseOptions { squeeze: Some(false), return_states: true, ..Default::default() };
    if let Some(x0) = x0 {
        opts.initial_state = ArrayArg::Vec1(x0.as_array().to_vec());
    }
    let t = t.as_array().to_vec();
    let r = if kind == "step" {
        control_rs::timeresp::step_response(&sys, Some(&t), &opts)
    } else {
        control_rs::timeresp::impulse_response(&sys, Some(&t), &opts)
    }
    .map_err(err)?;
    let x = r.x.ok_or_else(|| PyValueError::new_err("missing state trajectory"))?;
    let u = r.u.ok_or_else(|| PyValueError::new_err("missing input trajectory"))?;
    Ok((r.t.into_pyarray(py), nd3(py, &r.y.shape, r.y.data)?, nd3(py, &x.shape, x.data)?, nd3(py, &u.shape, u.data)?))
}

/// Returns `(t, y, x, u)` with `y` shaped `(noutputs, ninputs, nt)`, as python-control.
#[pyfunction]
#[pyo3(signature = (a, b, c, d, dt, t, x0=None))]
#[allow(clippy::too_many_arguments)]
fn step_response<'py>(py: Python<'py>, a: Arr2, b: Arr2, c: Arr2, d: Arr2, dt: f64, t: PyReadonlyArray1<f64>, x0: Option<PyReadonlyArray1<f64>>) -> PyResult<Resp<'py>> {
    multi_trace(py, "step", a, b, c, d, dt, t, x0)
}

#[pyfunction]
fn impulse_response<'py>(py: Python<'py>, a: Arr2, b: Arr2, c: Arr2, d: Arr2, dt: f64, t: PyReadonlyArray1<f64>) -> PyResult<Resp<'py>> {
    multi_trace(py, "impulse", a, b, c, d, dt, t, None)
}

/// Returns `(t, y, x)` with `y` shaped `(noutputs, nt)` and `x` `(nstates, nt)`.
#[pyfunction]
#[pyo3(signature = (a, b, c, d, dt, t, u, x0=None))]
#[allow(clippy::too_many_arguments)]
fn forced_response<'py>(py: Python<'py>, a: Arr2, b: Arr2, c: Arr2, d: Arr2, dt: f64, t: PyReadonlyArray1<f64>, u: Arr2, x0: Option<PyReadonlyArray1<f64>>) -> PyResult<(Bound<'py, PyArray1<f64>>, Out2<'py>, Out2<'py>)> {
    let sys: System = statespace(&a, &b, &c, &d, dt)?.into();
    let uv = u.as_array();
    let rows: Vec<Vec<f64>> = uv.rows().into_iter().map(|r| r.to_vec()).collect();
    let mut opts = ForcedResponseOptions { inputs: ArrayArg::Vec2(rows), squeeze: Some(false), return_states: Some(true), ..Default::default() };
    if let Some(x0) = x0 {
        opts.initial_state = ArrayArg::Vec1(x0.as_array().to_vec());
    }
    let t = t.as_array().to_vec();
    let r = control_rs::timeresp::forced_response(&sys, Some(&t), &opts).map_err(err)?;
    let x = r.x.ok_or_else(|| PyValueError::new_err("missing state trajectory"))?;
    let y2 = |shape: &[usize], data: Vec<f64>| -> PyResult<Out2<'py>> {
        let nt = r.t.len();
        let rows = if nt == 0 { 0 } else { data.len() / nt };
        let _ = shape;
        data.into_pyarray(py).reshape([rows, nt])
    };
    let y = y2(&r.y.shape, r.y.data)?;
    let x = y2(&x.shape, x.data)?;
    Ok((r.t.into_pyarray(py), y, x))
}

/// Complex response shaped `(noutputs, ninputs, len(omega))`.
#[pyfunction]
fn frequency_response<'py>(py: Python<'py>, a: Arr2, b: Arr2, c: Arr2, d: Arr2, dt: f64, omega: PyReadonlyArray1<f64>) -> PyResult<Bound<'py, PyArray3<num_complex::Complex64>>> {
    let s = statespace(&a, &b, &c, &d, dt)?;
    let w = omega.as_array().to_vec();
    let frd = s.frequency_response(&w).map_err(err)?;
    let (p, m, k) = (frd.fresp.len(), frd.fresp.first().map_or(0, |r| r.len()), w.len());
    let flat: Vec<num_complex::Complex64> = frd.fresp.into_iter().flatten().flatten().map(|z| num_complex::Complex64::new(z.re, z.im)).collect();
    flat.into_pyarray(py).reshape([p, m, k])
}

#[pyfunction]
fn hankel_singular_values<'py>(py: Python<'py>, a: Arr2, b: Arr2, c: Arr2, d: Arr2) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = statespace(&a, &b, &c, &d, 0.0)?;
    Ok(control_rs::hankel_singular_values(&s).map_err(err)?.into_pyarray(py))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(lyap, m)?)?;
    m.add_function(wrap_pyfunction!(dlyap, m)?)?;
    m.add_function(wrap_pyfunction!(care, m)?)?;
    m.add_function(wrap_pyfunction!(dare, m)?)?;
    m.add_function(wrap_pyfunction!(lqr, m)?)?;
    m.add_function(wrap_pyfunction!(dlqr, m)?)?;
    m.add_function(wrap_pyfunction!(place, m)?)?;
    m.add_function(wrap_pyfunction!(acker, m)?)?;
    m.add_function(wrap_pyfunction!(ctrb, m)?)?;
    m.add_function(wrap_pyfunction!(obsv, m)?)?;
    m.add_function(wrap_pyfunction!(ss_poles, m)?)?;
    m.add_function(wrap_pyfunction!(ss_zeros, m)?)?;
    m.add_function(wrap_pyfunction!(ss_dcgain, m)?)?;
    m.add_function(wrap_pyfunction!(ss2tf, m)?)?;
    m.add_function(wrap_pyfunction!(tf2ss, m)?)?;
    m.add_function(wrap_pyfunction!(c2d, m)?)?;
    m.add_function(wrap_pyfunction!(step_response, m)?)?;
    m.add_function(wrap_pyfunction!(impulse_response, m)?)?;
    m.add_function(wrap_pyfunction!(forced_response, m)?)?;
    m.add_function(wrap_pyfunction!(frequency_response, m)?)?;
    m.add_function(wrap_pyfunction!(hankel_singular_values, m)?)?;
    Ok(())
}
