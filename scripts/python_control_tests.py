#!/usr/bin/env python3
"""Time every python-control test with and without control-rs and write an HTML report.

Usage: python scripts/python_control_tests.py [--repeat N] [--out docs/python-control-tests.html]
"""

# Purpose: Benchmark python-control's own test suite under pure python-control and under control-rs.
# Rationale: The suite exercises the public API the way users do, so per-test time and outcome show
#   both drop-in correctness and where the Rust kernels change run time.
# Assumptions: python-control is installed with its tests/ package; control_rs is built in this env.
# Constraints: Tests import `control`, so the Rust run patches control's routed names in place.

import argparse
import html
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Loaded by the copied conftest.py. RS_PATCH=1 points control.<fn> at control_rs.<fn>;
# every run records, per test, how many calls control_rs served from Rust.
PATCH = r'''
import json, os, sys
import pytest
import control, control_rs

if os.environ.get("RS_PATCH") == "1":
    for name, fn in list(vars(control_rs).items()):
        if not hasattr(fn, "__wrapped_rust__"):
            continue
        orig = getattr(control, name, None)
        for modname, mod in list(sys.modules.items()):
            if (modname == "control" or modname.startswith("control.")) and orig is not None \
                    and getattr(mod, name, None) is orig:
                setattr(mod, name, fn)
        setattr(control, name, fn)

_hits = {}

@pytest.fixture(autouse=True)
def rs_count(request):
    control_rs.backend_stats(reset=True)
    yield
    _hits[request.node.nodeid] = sum(v["rust"] for v in control_rs.backend_stats(reset=True).values())

def pytest_sessionfinish(session):
    out = os.environ.get("RS_HITS")
    if out:
        with open(out, "w") as f:
            json.dump(_hits, f)
'''


def run_suite(python, testdir, patched, repeat, workdir):
    """Run the suite `repeat` times; return {nodeid: (min_seconds, outcome)} and rust hits."""
    times, outcomes, hits = defaultdict(list), {}, {}
    for i in range(repeat):
        tag = f"{'rust' if patched else 'python'}{i}"
        xml, hitfile = workdir / f"{tag}.xml", workdir / f"{tag}.json"
        env = dict(os.environ, MPLBACKEND="Agg", RS_PATCH="1" if patched else "0",
                   RS_HITS=str(hitfile))
        print(f"running {tag} ...", file=sys.stderr, flush=True)
        subprocess.run([python, "-m", "pytest", str(testdir), "-q", "-p", "no:cacheprovider",
                        "--ignore", str(testdir / "docstrings_test.py"),
                        f"--junitxml={xml}"], env=env, cwd=testdir.parent,
                       stdout=subprocess.DEVNULL, check=False)
        for case in ET.parse(xml).getroot().iter("testcase"):
            nodeid = f"{case.get('classname')}::{case.get('name')}"
            times[nodeid].append(float(case.get("time") or 0))
            kinds = {c.tag for c in case}
            outcomes[nodeid] = ("failed" if kinds & {"failure", "error"}
                                else "skipped" if "skipped" in kinds else "passed")
        if hitfile.exists():
            for k, v in json.loads(hitfile.read_text()).items():
                hits[junit_id(k)] = v
    return {k: (min(v), outcomes[k]) for k, v in times.items()}, hits


def junit_id(nodeid):
    """tests/a_test.py::Cls::name -> tests.a_test.Cls::name, the key JUnit XML gives."""
    path, *rest = nodeid.split("::")
    return ".".join([path.removesuffix(".py").replace("/", ".")] + rest[:-1]) + "::" + rest[-1]


def module_of(nodeid):
    return nodeid.split("::")[0].removeprefix("tests.")


def speedup(py, rs):
    return py / rs if rs > 0 else float("nan")


def fmt_ms(s):
    return f"{s * 1e3:.2f}"


def build_html(py, rs, hits, meta):
    ids = sorted(set(py) | set(rs))
    rows, mods = [], defaultdict(lambda: [0.0, 0.0, 0, 0])
    for k in ids:
        pt, po = py.get(k, (0.0, "missing"))
        rt, ro = rs.get(k, (0.0, "missing"))
        h = hits.get(k, 0)
        m = mods[module_of(k)]
        m[0] += pt; m[1] += rt; m[2] += 1; m[3] += h > 0
        rows.append((k, pt, rt, po, ro, h))

    tot_py = sum(r[1] for r in rows)
    tot_rs = sum(r[2] for r in rows)
    routed = [r for r in rows if r[5] > 0 and r[3] == r[4] == "passed"]
    r_py, r_rs = sum(r[1] for r in routed), sum(r[2] for r in routed)
    med = statistics.median([speedup(r[1], r[2]) for r in routed if r[2] > 0]) if routed else 0
    count = lambda col, o: sum(r[col] == o for r in rows)
    diffs = [r for r in rows if r[3] != r[4]]

    def outcome_cell(o):
        return f'<td class="o-{o}">{o}</td>'

    mod_rows = "\n".join(
        f"<tr><td>{html.escape(name)}</td><td>{n}</td><td>{nr}</td><td>{p:.2f}</td>"
        f"<td>{r:.2f}</td><td>{speedup(p, r):.2f}&times;</td></tr>"
        for name, (p, r, n, nr) in sorted(mods.items()))
    test_rows = "\n".join(
        f'<tr class="{"routed" if h else "plain"}{" diff" if po != ro else ""}">'
        f"<td>{html.escape(k.removeprefix('tests.'))}</td><td>{h}</td>"
        f"<td>{fmt_ms(pt)}</td><td>{fmt_ms(rt)}</td><td>{speedup(pt, rt):.2f}</td>"
        f"{outcome_cell(po)}{outcome_cell(ro)}</tr>"
        for k, pt, rt, po, ro, h in rows)
    diff_rows = "\n".join(
        f"<li><code>{html.escape(r[0].removeprefix('tests.'))}</code>: python-control "
        f"{r[3]}, control-rs {r[4]}</li>" for r in diffs) or "<li>None.</li>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>python-control test suite: control-rs vs pure python-control</title>
<style>
  body {{ font: 16px/1.6 Georgia, "Times New Roman", serif; color: #222; background: #fdfdfb;
         max-width: 64rem; margin: 3rem auto; padding: 0 1.25rem; }}
  h1 {{ font-size: 1.8rem; margin-bottom: .2rem; }}
  .sub {{ color: #666; font-style: italic; margin-top: 0; }}
  h2 {{ font-size: 1.2rem; border-bottom: 1px solid #ddd; padding-bottom: .2rem; margin-top: 2.2rem; }}
  code {{ font-family: Menlo, Consolas, monospace; font-size: .85em; }}
  table {{ border-collapse: collapse; width: 100%; font-size: .85rem; }}
  td, th {{ text-align: left; padding: .25rem .5rem; border-bottom: 1px solid #eee; }}
  th {{ cursor: pointer; background: #f3f2ee; position: sticky; top: 0; }}
  td:nth-child(n+2) {{ font-variant-numeric: tabular-nums; }}
  .o-failed {{ color: #b00020; font-weight: bold; }} .o-skipped {{ color: #888; }}
  tr.diff td {{ background: #fff1ee; }}
  .note {{ font-size: .9rem; color: #555; }}
  a {{ color: #8a3b12; }}
  #tests tbody tr.hidden {{ display: none; }}
</style>
</head>
<body>
<p><a href="index.html">&larr; py-control-rs</a></p>
<h1>python-control&rsquo;s test suite under control-rs</h1>
<p class="sub">Every test from python-control {meta['control']}, timed under pure python-control and
with control-rs routed in.</p>

<h2>Summary</h2>
<table>
<tr><th></th><th>pure python-control</th><th>control-rs</th></tr>
<tr><td>Passed</td><td>{count(3, 'passed')}</td><td>{count(4, 'passed')}</td></tr>
<tr><td>Failed</td><td>{count(3, 'failed')}</td><td>{count(4, 'failed')}</td></tr>
<tr><td>Skipped</td><td>{count(3, 'skipped')}</td><td>{count(4, 'skipped')}</td></tr>
<tr><td>Total test time, all {len(rows)} tests (s)</td><td>{tot_py:.2f}</td><td>{tot_rs:.2f}</td></tr>
<tr><td>Total test time, {len(routed)} tests that reached Rust (s)</td><td>{r_py:.2f}</td><td>{r_rs:.2f}</td></tr>
</table>
<p>Over the {len(routed)} passing tests that made at least one call served by Rust, the total
speedup is <b>{speedup(r_py, r_rs):.2f}&times;</b> and the median per-test speedup is
<b>{med:.2f}&times;</b>. The other tests never reach a Rust kernel, so their ratio is noise around 1.</p>

<h2>Outcome differences</h2>
<ul>{diff_rows}</ul>

<h2>By module</h2>
<table>
<thead><tr><th>Module</th><th>Tests</th><th>Reached Rust</th><th>python-control (s)</th>
<th>control-rs (s)</th><th>Speedup</th></tr></thead>
<tbody>{mod_rows}</tbody>
</table>

<h2>Every test</h2>
<p class="note">Times in ms. &ldquo;Rust calls&rdquo; counts calls control-rs served from Rust during
that test. Speedup is python-control time &divide; control-rs time. Click a header to sort.</p>
<p><label><input type="checkbox" id="onlyrouted"> Only tests that reached Rust</label>
&nbsp; <input id="filter" placeholder="filter by name" size="30"></p>
<table id="tests">
<thead><tr><th>Test</th><th>Rust calls</th><th>python-control</th><th>control-rs</th>
<th>Speedup</th><th>python-control</th><th>control-rs</th></tr></thead>
<tbody>
{test_rows}
</tbody>
</table>

<h2>Method</h2>
<p class="note">python-control&rsquo;s <code>control/tests</code> package was copied and run with
pytest twice per repeat: once unmodified, once with each routed <code>control.&lt;fn&gt;</code> (and
the same name in <code>control</code>&rsquo;s submodules) replaced by the control-rs function.
Each suite ran {meta['repeat']} time(s); a test&rsquo;s time is the minimum over runs of the pytest
JUnit time (setup, call and teardown). <code>docstrings_test.py</code> is left out because it needs
<code>numpydoc</code>. Calls python-control makes internally through names bound before patching
still run in python-control.</p>
<p class="note">Generated {meta['date']} by <code>scripts/python_control_tests.py</code> on
{html.escape(meta['machine'])}, Python {meta['python']}, numpy {meta['numpy']}.</p>

<script>
const tbody = document.querySelector('#tests tbody');
const only = document.getElementById('onlyrouted'), filt = document.getElementById('filter');
function apply() {{
  const q = filt.value.toLowerCase();
  for (const tr of tbody.rows)
    tr.classList.toggle('hidden', (only.checked && !tr.classList.contains('routed')) ||
                                  (q && !tr.cells[0].textContent.toLowerCase().includes(q)));
}}
only.onchange = apply; filt.oninput = apply;
document.querySelectorAll('#tests th').forEach((th, i) => {{
  let asc = false;
  th.onclick = () => {{
    asc = !asc;
    const rows = [...tbody.rows], num = i >= 1 && i <= 4;
    rows.sort((a, b) => {{
      const x = a.cells[i].textContent, y = b.cells[i].textContent;
      const c = num ? (parseFloat(x) || 0) - (parseFloat(y) || 0) : x.localeCompare(y);
      return asc ? c : -c;
    }});
    tbody.append(...rows);
  }};
}});
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeat", type=int, default=3, help="runs per suite; minimum time is kept")
    ap.add_argument("--out", default="docs/python-control-tests.html")
    args = ap.parse_args()

    import control
    import numpy

    src = Path(control.__file__).parent / "tests"
    if not src.is_dir():
        sys.exit(f"python-control has no tests package at {src}")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        testdir = work / "tests"
        shutil.copytree(src, testdir)
        (testdir / "_rs_patch.py").write_text(PATCH)
        conftest = testdir / "conftest.py"
        conftest.write_text("from tests._rs_patch import *  # noqa\n" + conftest.read_text())
        py, _ = run_suite(sys.executable, testdir, False, args.repeat, work)
        rs, hits = run_suite(sys.executable, testdir, True, args.repeat, work)

    meta = dict(control=control.__version__, numpy=numpy.__version__, repeat=args.repeat,
                python=platform.python_version(),
                machine=f"{platform.machine()} {platform.system()}",
                date=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_html(py, rs, hits, meta))
    print(out, file=sys.stderr)


if __name__ == "__main__":
    main()
