"""run_python: run a short Python snippet in a separate process with a timeout and rlimits.

NOT a security sandbox: the child can still reach the network and files the host user can read.
It is therefore disabled by default (``ENABLE_RUN_PYTHON=false`` removes the tool from agents).
Enable it only for trusted users or behind a hardened container (no network, read-only fs,
memory/CPU limits). The rlimits below are best-effort hardening for that case, not a boundary.
"""

import os
import subprocess
import sys
import tempfile

from langchain.tools import tool

TIMEOUT_S = 10
MAX_OUTPUT = 4000
MAX_MEMORY_BYTES = 1024 * 1024 * 1024
MAX_FILE_BYTES = 10 * 1024 * 1024

# Set limits inside the child (no preexec_fn: unsafe with threads in the API server), then exec
# the user's code. Passed as sys.argv[1] so the user program sees a normal -I interpreter.
_HARDENED_RUNNER = """\
import resource, sys
for _res, _lim in (
    (resource.RLIMIT_CPU, ({cpu}, {cpu})),
    (resource.RLIMIT_AS, ({mem}, {mem})),
    (resource.RLIMIT_FSIZE, ({fsize}, {fsize})),
    (resource.RLIMIT_NOFILE, (64, 64)),
):
    try:
        resource.setrlimit(_res, _lim)
    except (ValueError, OSError):
        pass
exec(compile(sys.argv[1], "<run_python>", "exec"), {{"__name__": "__main__"}})
"""


def _command(code: str) -> list[str]:
    if os.name == "posix":
        runner = _HARDENED_RUNNER.format(
            cpu=TIMEOUT_S + 1, mem=MAX_MEMORY_BYTES, fsize=MAX_FILE_BYTES
        )
        return [sys.executable, "-I", "-c", runner, code]
    return [sys.executable, "-I", "-c", code]


@tool
def run_python(code: str) -> str:
    """Run a short Python script and return its stdout/stderr. Use for data analysis or
    calculations too complex for the calculator. Print the values you need.
    """
    with tempfile.TemporaryDirectory() as cwd:
        try:
            p = subprocess.run(
                _command(code),
                capture_output=True,
                text=True,
                timeout=TIMEOUT_S,
                cwd=cwd,
                env={"SYSTEMROOT": "C:\\Windows"} if sys.platform == "win32" else {},
            )
        except subprocess.TimeoutExpired:
            return f"error: timed out after {TIMEOUT_S}s"
    out = p.stdout + (f"\n[stderr]\n{p.stderr}" if p.stderr else "")
    return (out or "(no output)")[:MAX_OUTPUT]
