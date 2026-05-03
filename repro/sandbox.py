"""Daytona sandbox wrapper.

Each call to `run_python` provisions a fresh sandbox, installs the requested
pip packages, executes the given code, captures stdout/stderr, and tears the
sandbox down. Sandbox lifetime is scoped to a single execution.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass


# Prepended to every script we run. Makes json.dumps tolerate numpy scalars
# and arrays so the Coder agent's output can be parsed even when it forgets
# to cast np.int64 / np.float64 to native Python types.
_JSON_NUMPY_SHIM = '''\
import json as _json
try:
    import numpy as _np
    _orig_dumps = _json.dumps
    def _np_default(o):
        if isinstance(o, _np.integer):
            return int(o)
        if isinstance(o, _np.floating):
            return float(o)
        if isinstance(o, _np.ndarray):
            return o.tolist()
        raise TypeError(f"not JSON serialisable: {type(o).__name__}")
    def _dumps(obj, **kw):
        kw.setdefault("default", _np_default)
        return _orig_dumps(obj, **kw)
    _json.dumps = _dumps
except ImportError:
    pass
'''


@dataclass
class SandboxResult:
    ok: bool
    stdout: str
    stderr: str
    exit_code: int
    duration_s: float
    sandbox_id: str | None


def run_python(
    code: str,
    pip_packages: list[str] | None = None,
    timeout_s: int = 120,
) -> SandboxResult:
    """Run Python code in a freshly created Daytona sandbox.

    Daytona's SDK is imported lazily so that import-time failures do not break
    the rest of the app when a developer is iterating without a Daytona key.
    """
    api_key = os.getenv("DAYTONA_API_KEY")
    if not api_key:
        return SandboxResult(
            ok=False,
            stdout="",
            stderr="DAYTONA_API_KEY is not set.",
            exit_code=-1,
            duration_s=0.0,
            sandbox_id=None,
        )

    try:
        from daytona import Daytona, DaytonaConfig  # type: ignore
    except ImportError as exc:
        return SandboxResult(
            ok=False,
            stdout="",
            stderr=f"daytona SDK not installed: {exc}",
            exit_code=-1,
            duration_s=0.0,
            sandbox_id=None,
        )

    started = time.time()
    daytona = Daytona(DaytonaConfig(api_key=api_key))
    sandbox = daytona.create()
    sandbox_id = getattr(sandbox, "id", None)

    try:
        if pip_packages:
            install_cmd = "pip install -q " + " ".join(pip_packages)
            install = sandbox.process.exec(install_cmd, timeout=timeout_s)
            install_stderr = getattr(install, "stderr", "") or ""
            install_exit = getattr(install, "exit_code", 0)
            if install_exit not in (0, None):
                return SandboxResult(
                    ok=False,
                    stdout=getattr(install, "stdout", "") or "",
                    stderr=f"pip install failed: {install_stderr}",
                    exit_code=install_exit,
                    duration_s=time.time() - started,
                    sandbox_id=sandbox_id,
                )

        response = sandbox.process.code_run(_JSON_NUMPY_SHIM + "\n" + code, timeout=timeout_s)
        stdout = (
            getattr(response, "result", None)
            or getattr(response, "stdout", None)
            or ""
        )
        stderr = getattr(response, "stderr", "") or ""
        exit_code = getattr(response, "exit_code", 0) or 0
        return SandboxResult(
            ok=exit_code == 0 and not stderr.strip().lower().startswith("traceback"),
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            duration_s=time.time() - started,
            sandbox_id=sandbox_id,
        )
    finally:
        try:
            sandbox.delete()
        except Exception:
            pass
