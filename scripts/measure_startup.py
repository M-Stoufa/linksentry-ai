"""Measure end-to-end application startup against a local health endpoint.

This starts the real uvicorn factory, polls ``/ready`` on 127.0.0.1 only, and
records the time until the model is loaded. No submitted or sample URL is
opened. The database is a temporary file outside the repository.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def wait_ready(port: int, timeout: float) -> float:
    started = time.perf_counter()
    deadline = started + timeout
    url = f"http://127.0.0.1:{port}/ready"
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as response:
                if response.status == 200:
                    return time.perf_counter() - started
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.1)
    raise TimeoutError(f"service did not become ready within {timeout:.0f}s")


def run_once(model: Path, port: int, timeout: float, uvicorn: Path) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="linksentry-startup-") as directory:
        database = Path(directory) / "startup.db"
        log_path = Path(directory) / "uvicorn.log"
        environment = {
            **os.environ,
            "MODEL_PATH": str(model.resolve()),
            "DATABASE_PATH": str(database),
            "LLM_PROVIDER": "none",
            "APP_ENV": "development",
            "LOG_LEVEL": "WARNING",
            "PYTHONUNBUFFERED": "1",
        }
        command = [
            str(uvicorn),
            "--factory",
            "phishing_url_detector.api:create_app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ]
        started = time.perf_counter()
        with log_path.open("wb") as log:
            process = subprocess.Popen(  # noqa: S603 - fixed local command, no shell
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
                start_new_session=True,
            )
            try:
                ready_seconds = wait_ready(port, timeout)
                total_seconds = time.perf_counter() - started
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/version", timeout=5.0
                ) as response:
                    version = json.loads(response.read().decode("utf-8"))
                return {
                    "model": str(model),
                    "ready_seconds": round(ready_seconds, 3),
                    "total_seconds": round(total_seconds, 3),
                    "version": version,
                }
            finally:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
                if process.returncode not in (0, -signal.SIGTERM):
                    log.seek(0)
                    sys.stderr.write(log.read().decode("utf-8", errors="replace")[-4000:])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--uvicorn", type=Path, default=Path(".venv/bin/uvicorn"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    results = []
    for index in range(args.runs):
        result = run_once(args.model, args.port, args.timeout, args.uvicorn)
        result["run"] = index + 1
        results.append(result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
