"""Execution/export provenance; does not participate in evaluation identity."""

from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform


def code_fingerprint():
    root=Path(__file__).resolve().parents[1]
    paths=sorted(list((root/"task2drone").rglob("*.py"))+list((root/"sim"/"codesign_sim").rglob("*.py")))
    digest=hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def runtime_provenance():
    packages={}
    for name in ("mujoco","numpy"):
        try:
            packages[name]=version(name)
        except PackageNotFoundError:
            packages[name]=None
    return {"time_utc":datetime.now(timezone.utc).isoformat(),"code_sha256":code_fingerprint(),
            "software":{"python":platform.python_version(),"system":platform.system(),
                        "machine":platform.machine(),**packages}}
