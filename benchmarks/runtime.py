"""Isolate optional engines in their own interpreters. Never import one for another's timing."""

import os
import platform
import shutil
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timezone

from . import THREAD_LIMITS
from .fixtures import ROOT, DATA, digest, load
from .records import write

PEERS = ("geomdl", "splipy", "rhino3dm")
ENGINES = ("mm", "sm", "oc", "scipy", *PEERS)
NAMES = {
    "mm": "mmcore",
    "sm": "SMLib",
    "oc": "pythonocc-core",
    "smdef": "SMLib (automatic fit tolerance)",
    "ocapi": "OCCT GeomAPI_IntSS",
    "mmtuple": "mmcore tuple",
    "bez-cold": "mmcore bez_csx",
    "bez-cache": "mmcore bez_csx (shared context)",
}


def family(engine):
    if engine in ("mmtuple", "bez-cold", "bez-cache"):
        return "mm"
    return {"smdef": "sm", "ocapi": "oc"}.get(engine, engine)


def interpreter(engine):
    provider = family(engine)
    key = "MMCORE_OCC_PYTHON" if provider == "oc" else "MMCORE_PEER_PYTHON" if provider in PEERS else None
    # Resolving the interpreter symlink would drop its venv.
    return os.path.abspath(os.path.expanduser(os.environ.get(key, sys.executable))) if key else sys.executable


def revision(*args):
    if not (ROOT / ".git").exists():
        return None
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class WorkerError(RuntimeError):
    """The worker did not produce a usable result."""


class Run:
    def __init__(self, out, engines, timeout):
        self.out = out
        self.engines = engines
        self.timeout = timeout
        self.failed = []
        self.environment = os.environ.copy()
        self.environment.pop("PYTHONPATH", None)
        self.environment.update({k: "1" for k in THREAD_LIMITS})
        for name in ("SMLIB_PYEXT_LIB", "USD_BREP_ROOT"):
            if name in self.environment:
                self.environment[name] = os.path.abspath(os.path.expanduser(self.environment[name]))

    def launch(self, label, engine, *args):
        path = self.out / "logs" / (label + ".log")
        path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [interpreter(engine), "-B", "-m", "benchmarks.worker", str(self.out), engine, *map(str, args)]
        start = time.monotonic()
        error = None
        with path.open("w") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=self.environment, stdout=log, stderr=subprocess.STDOUT)
            try:
                while True:
                    try:
                        code = proc.wait(
                            timeout=min(1.0, max(0.01, self.timeout - (time.monotonic() - start)))
                        )
                        if code:
                            error = f"exit {code}"
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() - start >= self.timeout:
                            error = f"timed out after {self.timeout:g} s"
                            break
                        if sys.platform in ("darwin", "linux") and shutil.which("ps"):
                            rss = subprocess.run(
                                ["ps", "-o", "rss=", "-p", str(proc.pid)],
                                capture_output=True,
                                text=True,
                                check=False,
                            ).stdout.strip()
                            if rss.isdigit() and int(rss) > 4 * 1024 * 1024:
                                error = "exceeded 4 GiB RSS"
                                break
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        if error:
            tail = path.read_text(errors="replace").strip().splitlines()
            raise WorkerError(f"{label} {error} ({path.name}) " + (tail[-1] if tail else ""))

    def record_failure(self, label, exc):
        self.failed.append({"task": label, "error": str(exc) or type(exc).__name__})
        write(self.out / "failures.json", self.failed)
        print(f"FAILED {label}: {exc}", file=sys.stderr, flush=True)

    def preflight(self, config):
        versions = {}
        for engine in self.engines:
            hint = {
                "oc": " Set MMCORE_OCC_PYTHON to the pythonocc interpreter.",
                "sm": " Build benchmarks/smlib and set SMLIB_PYEXT_LIB to its library directory.",
            }.get(engine, "")
            if engine in PEERS:
                hint = " Set MMCORE_PEER_PYTHON to the spline-library interpreter."
            try:
                self.launch("check-" + engine, engine, "versions")
            except (OSError, WorkerError) as exc:
                raise RuntimeError(f"Cannot load {NAMES.get(engine,engine)}. {exc}.{hint}") from exc
            versions[engine] = load(self.out / "versions" / (engine + ".json"))
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())
        info = dict(
            checkout_version=project["tool"]["poetry"]["version"],
            utc=datetime.now(timezone.utc).isoformat(),
            revision=revision("rev-parse", "HEAD"),
            tracked_changes=revision(
                "status", "--porcelain", "--untracked-files=no", "--", "mmcore", "benchmarks"
            ),
            os=platform.platform(),
            cpu=platform.machine(),
            python=platform.python_version(),
            versions=versions,
            input_archive_sha256=digest((DATA / "inputs.json.gz").read_bytes()),
            plan_sha256=digest((DATA / "plan.json").read_bytes()),
            thread_limits={k: self.environment[k] for k in THREAD_LIMITS},
            config=config,
        )
        installed = versions.get("mm", {}).get("distribution_version")
        if installed and installed != info["checkout_version"]:
            print(f"Using checkout {info['checkout_version']} (distribution metadata: {installed}).")
        write(self.out / "environment.json", info)
        return info
