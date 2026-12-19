# PyO3 bindings for control-rs

Goal: a Python package, `control_rs`, usable as `import control_rs as ct` in
place of `import control as ct`, backed by the Rust crate
[dapperfu/control-rs](https://github.com/dapperfu/control-rs).

## Design

- `import control-rs as ct` is not valid Python (a hyphen is not allowed in a
  module name). The distribution is named `control-rs`; the import name is
  `control_rs`.
- Hybrid drop-in: `control_rs` re-exports the entire `control` namespace, then
  overrides the functions that have a Rust implementation. Overrides take and
  return python-control objects (`StateSpace`, `TransferFunction`,
  `TimeResponseData`, `FrequencyResponseData`), so downstream code is unchanged.
- An override falls back to python-control when it sees an argument or
  system form it does not route to Rust (MIMO where unsupported, extra keyword
  arguments, unsupported methods), or when the Rust side raises. Fallback is
  silent by default; `control_rs.backend_stats()` reports counts.
- The native module `control_rs._native` takes and returns numpy arrays only
  (mechanism); the Python layer decides routing (policy).
- control-rs depends on RLICOT through `path = "../RLICOT"`. Both repositories
  are git submodules under `vendor/`, so that relative path resolves.

Rust-backed functions: `lyap`, `dlyap`, `care`, `dare`, `lqr`, `dlqr`,
`place`, `acker`, `ctrb`, `obsv`, `poles`, `zeros`, `dcgain`, `ss2tf`,
`tf2ss`, `c2d`/`sample_system`, `step_response`, `impulse_response`,
`forced_response`, `frequency_response`, `hankel_singular_values`/`hsvd`.

## Questions (answered with defaults; user was not available during Build)

1. Import name given `control-rs` is invalid syntax? → `control_rs`.
2. Full Rust reimplementation of every object, or hybrid with fallback? → hybrid.
3. Return python-control objects or Rust-native objects? → python-control objects.
4. Should fallback warn? → no; counted, opt-in warning via `CONTROL_RS_WARN_FALLBACK=1`.
5. Pin control-rs to a commit or track main? → submodule pinned to a commit.
6. Python version floor? → 3.10 (abi3-py310 wheel).
7. Build backend? → maturin.
8. numpy 1.x support? → numpy >= 1.24.
9. Notebook benchmark sizes? → n = 2, 8, 32, 128, single-threaded BLAS not forced.
10. Benchmarks verify agreement before timing? → yes, mismatches reported, not timed.
11. Debian packaging? → none (packaging rule then does not apply).
12. CI workflow? → GitHub Actions build + test on Linux.

## TODO

- [x] Save this plan to `plans/`
- [x] Add control-rs and RLICOT as submodules under `vendor/`
- [x] Add `Cargo.toml` for the extension crate
- [x] Add `src/lib.rs` native bindings
- [x] Add `pyproject.toml`
- [x] Add `python/control_rs/__init__.py` drop-in layer
- [x] Add `tests/test_parity.py`
- [x] Add `notebooks/benchmark.ipynb`
- [ ] Add `README.md`
- [ ] Add `.gitignore` and CI workflow
