# py-control-rs

A drop-in replacement for [python-control](https://github.com/python-control/python-control)
whose numeric kernels run in Rust, through PyO3 bindings to
[control-rs](https://github.com/dapperfu/control-rs).

```python
import control as ct        # before
import control_rs as ct     # after: same code, Rust underneath
```

> The distribution is named `control-rs`; the import name is `control_rs`.
> `import control-rs` is not valid Python because a module name cannot contain a hyphen.

## Authorship

This project was done at the direction of a **Master of Engineering specializing in controls**,
who set the goals, the scope and the acceptance criteria. All of the code, tests,
packaging, benchmark notebook and this README were written by an AI coding agent (Claude),
and the agent's results were checked against python-control by an automated parity test
suite. Treat it as agentic-coded software: read the tests and the parity table before you
depend on it.

## How it works

```
your code ──► control_rs  (Python: routing policy, python-control objects)
                 │  call is supported?          otherwise / on error
                 ▼                                      ▼
           control_rs._native (PyO3, numpy in/out)   control (python-control)
                 ▼
           control-rs + RLICOT (pure Rust: faer, SLICOT port)
```

- `control_rs` re-exports **every** public name of `control`, so nothing is missing.
- 24 functions are routed to Rust when the call is one the native layer handles:
  a `StateSpace` system, numeric `dt` (0 or > 0), and default `method` options.
- Anything else falls back to python-control, and so does any call the Rust side rejects.
  So error types and messages are python-control's own.
- Results are python-control objects (`StateSpace`, `TransferFunction`,
  `TimeResponseData`, `FrequencyResponseData`), so plotting and downstream code work unchanged.

| Area | Rust-routed functions |
| --- | --- |
| Matrix equations | `lyap`, `dlyap`, `care`, `dare` |
| State feedback | `lqr`, `dlqr`, `place`, `acker`, `place_acker`, `ctrb`, `obsv` |
| LTI properties | `poles`, `zeros`, `dcgain`, `hankel_singular_values`, `hsvd` |
| Conversion / sampling | `ss2tf`, `tf2ss` (SISO), `sample_system`, `c2d` |
| Time response | `step_response`, `impulse_response`, `forced_response` |
| Frequency response | `frequency_response` |

### Runtime controls

```python
import control_rs as ct
ct.backend_stats()          # {'lqr': {'rust': 3, 'python': 0}, ...}
ct.use_rust(False)          # pure python-control for A/B comparisons
```

| Environment variable | Effect |
| --- | --- |
| `CONTROL_RS_DISABLE=1` | start with Rust routing off |
| `CONTROL_RS_WARN_FALLBACK=1` | warn when a Rust path fails and python-control is used |

## Install

Rust (stable, edition 2024) and Python ≥ 3.10 are required to build from source.

```bash
git clone --recurse-submodules https://github.com/dapperfu/py-control-rs
```

```bash
cd py-control-rs && pip install ".[dev]"
```

For development, build in place with maturin:

```bash
maturin develop --release
```

`vendor/control-rs` and `vendor/RLICOT` are git submodules. control-rs finds RLICOT at
`../RLICOT`, and this layout satisfies that.

## Tests

```bash
pytest
```

[tests/test_parity.py](tests/test_parity.py) runs each routed function through both backends
on the same input, at `rtol=1e-8`. It also checks that Rust actually served the call, that
unsupported calls fall back, and that errors match.

## Benchmarks

[notebooks/benchmark.ipynb](notebooks/benchmark.ipynb) runs the same calls through
`import control as ct` and `import control_rs as ct2`. It checks that the two agree, then times both.
The table shows speedup, python-control time ÷ control-rs time, on random stable 2-input,
2-output systems of state dimension *n*. Above 1× means Rust is faster.

| Function | n=2 | n=8 | n=32 |
| --- | --- | --- | --- |
| `lyap` | 4.4× | 5.0× | 1.7× |
| `dlyap` | 20.5× | 14.7× | 1.7× |
| `care` | 17.2× | 4.2× | 0.9× |
| `dare` | 29.3× | 7.7× | 0.6× |
| `lqr` | 70.9× | 4.8× | 2.7× |
| `dlqr` | 34.2× | 29.1× | 0.8× |
| `place` | 7.7× | 2027.8×¹ | mismatch |
| `ctrb` | 5.4× | 1.1× | 1.4× |
| `obsv` | 2.6× | 3.5× | 1.1× |
| `poles` | 0.8× | 0.9× | 0.4× |
| `dcgain` | 15.7× | 6.2× | 8.4× |
| `c2d` | 0.4× | 0.9× | 2.8× |
| `step_response` | 12.2× | 22.5× | 14.7× |
| `forced_response` | 14.6× | 18.1× | 4.6× |
| `frequency_response` | 27.5× | 8.1× | 0.8× |

¹ scipy's `place_poles` (YT method) hit its iteration limit on this problem and took about 0.8 s.
The speedup reflects that case, not typical behaviour.

Takeaways:

- Rust wins most on small systems and simulations, where Python per-call overhead dominates.
- For larger *n*, the Riccati solvers and `poles` are on par with, or slower than, LAPACK through numpy/scipy.
- If speed matters for large systems, measure your own workload with `use_rust(False)` as the baseline.

The machine was an x86_64 Linux box with Python 3.12.3, numpy 2.5.5, python-control 0.10.2 and
`OPENBLAS_NUM_THREADS=1`. Other compile jobs were running at the time, so treat single cells as
±30 %. Re-run the notebook for numbers on your own machine.

## Known differences from python-control

- **`place` with more than one input.** The gain is not unique. Both backends place the
  closed-loop poles where asked, but the gain matrices can differ. The benchmark compares
  closed-loop eigenvalues for this reason. At n=32 the placed eigenvalues disagreed beyond
  tolerance.
- **`zeros`.** Without slycot, python-control can report numerically infinite zeros
  (seen: −4.6e17). control-rs does not report them. control-rs also computes MIMO
  non-square zeros and `hankel_singular_values` without slycot, where python-control raises.
- **`frequency_response` rounding.** Values agree with python-control to within a few
  ulps but are not bit-identical, so python-control's own `frd_test.py::test_frequency_response`
  (exact equality against `sys(1j*omega)`) fails. All other python-control 0.10.2 tests that
  pass without control-rs also pass with it.
- **Methods.** Only module-level functions are routed. Methods on python-control objects,
  such as `sys.poles()` or `sys.sample()`, still run in python-control.
- **Not routed.** Transfer-function inputs to the time and frequency responses, `dt=True`,
  lists of systems, `params`, `input_indices`/`output_indices` and non-default solver
  `method`s all fall back to python-control.

## Project layout

```
src/lib.rs                    PyO3 module control_rs._native (numpy in/out only)
python/control_rs/__init__.py drop-in layer: re-export + routing + fallback
tests/test_parity.py          parity suite against python-control
notebooks/benchmark.ipynb     side-by-side benchmark
vendor/control-rs, vendor/RLICOT   Rust sources (git submodules)
plans/                        build plan and design decisions
```

## License

BSD-3-Clause, the same as python-control and control-rs.
