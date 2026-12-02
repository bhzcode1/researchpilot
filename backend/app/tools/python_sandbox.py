"""run_python: run a short Python snippet in a separate process with a timeout."""

import subprocess
import sys
import tempfile

from langchain.tools import tool

TIMEOUT_S = 10
MAX_OUTPUT = 4000


@tool
def run_python(code: str) -> str:
    """Run a short Python script and return its stdout/stderr. Use for data analysis or
    calculations too complex for the calculator. Print the values you need.
    """
    # shortcut: a child process (isolated mode, empty env, temp cwd, timeout) is not a real
    # sandbox: it can still reach the network and files. Human approval (middleware) guards it;
    # move to a locked-down container (no network, read-only fs, memory cap) before deploy.
    with tempfile.TemporaryDirectory() as cwd:
        try:
            p = subprocess.run(
                [sys.executable, "-I", "-c", code],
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
