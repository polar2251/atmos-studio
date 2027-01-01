"""Run every tests/test_*.py module in its own process, several at a time.

Modules that assert wall-clock budgets run alone afterwards, so parallel load cannot fail them.
Each process gets a private home and temp directory, because tests write to ~/.atmos and the temp folder.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_TIMEOUT_S = 600

# Modules with an assertion on elapsed time or a very short wait. Add a module here when it gains one.
TIMED_MODULES = frozenset(
    {
        "test_analysis",
        "test_benchmarks",
        "test_carbon_council_s1_physics",
        "test_carbon_council_s2_scaling",
        "test_carbon_council_s3_render",
        "test_carbon_council_s4_ux",
        "test_convert_and_styles",
        "test_core_modules",
        "test_diagnostics",
        "test_gui_bar_dedup",
        "test_isosurfaces",
        "test_p2_mcp_build_and_live_bridge",
        "test_packer_and_scan",
        "test_pipeline",
        "test_relax_worker",
    }
)


def kill_tree(proc: subprocess.Popen[bytes]) -> None:
    """Kill a timed-out test process together with everything it started."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], check=False, capture_output=True)
    else:
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def run_module(name: str) -> tuple[str, int, float, str]:
    """Run one test module and return its name, exit code, duration, and combined output."""
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="atmos_ci_", ignore_cleanup_errors=True) as tmp:
        home, temp = Path(tmp, "home"), Path(tmp, "tmp")
        home.mkdir()
        temp.mkdir()
        env = dict(os.environ, HOME=str(home), USERPROFILE=str(home), PYTHONIOENCODING="utf-8")
        env.update(dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(temp)))
        cmd = [sys.executable, "-X", "faulthandler", "-m", "unittest", f"tests.{name}", "-v"]
        log = Path(tmp, "output.log")
        # A file, not a pipe: a leftover grandchild holding a pipe open would block us past the timeout.
        with log.open("wb") as out:
            proc = subprocess.Popen(
                cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=os.name != "nt"
            )
            try:
                code = proc.wait(timeout=MODULE_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                kill_tree(proc)
                code = 124
        text = log.read_bytes().decode("utf-8", "replace")
        if code == 124:
            text += f"\nTIMEOUT after {MODULE_TIMEOUT_S} s\n"
    return name, code, time.perf_counter() - start, text


def main() -> int:
    """Run the suite and return a non-zero exit code if any module fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", nargs="*", help="Module names such as test_look (default: all)")
    parser.add_argument("--jobs", type=int, default=3, help="Modules to run at the same time (default: 3)")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    found = {p.stem: p.stat().st_size for p in (ROOT / "tests").glob("test_*.py")}
    unknown = (set(args.modules) | TIMED_MODULES) - set(found)
    if not found or unknown:
        print(f"Unknown or missing test modules: {sorted(unknown)}")
        return 2
    selected = args.modules or list(found)
    # Largest files first: they are the slowest, and starting them late would leave workers idle.
    shared = sorted((m for m in selected if m not in TIMED_MODULES), key=found.__getitem__, reverse=True)
    timed = sorted(m for m in selected if m in TIMED_MODULES)

    results: list[tuple[str, int, float]] = []

    def report(result: tuple[str, int, float, str]) -> None:
        name, code, seconds, output = result
        print(f"=== tests.{name} (exit {code}, {seconds:.1f} s) ===\n{output}", flush=True)
        results.append((name, code, seconds))

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for future in as_completed([pool.submit(run_module, m) for m in shared]):
            report(future.result())
    for name in timed:
        report(run_module(name))

    print("Slowest:", ", ".join(f"{n} {s:.0f} s" for n, _, s in sorted(results, key=lambda r: -r[2])[:8]))
    failed = [(n, c) for n, c, _ in results if c != 0]
    print(f"{len(results) - len(failed)} of {len(results)} modules passed", flush=True)
    if failed:
        print("FAILED MODULES:", failed, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
