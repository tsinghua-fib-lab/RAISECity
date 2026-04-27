"""Helper to install env-road / env-parcel / env-tree deps into Blender's bundled Python.

Blender ships its own Python interpreter. Packages installed via ``uv``
into the project venv are *not* visible to Blender. This helper finds
the Blender Python via ``blender --python-expr "..."`` and runs
``pip install --user`` for the deps the bundled blender_scripts need.

``mosstool`` is intentionally NOT installed into Blender Python because
``osm_to_pb.py`` runs in the host (uv) environment, not inside Blender.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from typing import List

# Packages required by env_road_network.py / env_parcel_mesh.py *inside* Blender.
BLENDER_DEPS: List[str] = [
    "pyproj",
    "shapely",
    "geopandas",
    "rasterio",
    "opensimplex",
    "pycityproto",
    "protobuf",
]


def _resolve_blender(blender_path: str | None) -> str:
    if blender_path:
        return blender_path
    env_path = os.environ.get("BLENDER_PATH")
    if env_path:
        return env_path
    return "blender"


def _find_blender_python(blender: str) -> str:
    """Run blender headlessly and ask it to print sys.executable."""
    cmd = [blender, "-b", "--python-expr", "import sys; print('PY=' + sys.executable)"]
    print(f"[install-deps] probing Blender python: {' '.join(shlex.quote(c) for c in cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = proc.stdout + proc.stderr
    for line in out.splitlines():
        if line.startswith("PY="):
            python_path = line[3:].strip()
            if python_path and os.path.exists(python_path):
                return python_path
    raise RuntimeError(
        "could not locate Blender's Python interpreter. "
        f"stdout/stderr was:\n{out}"
    )


def run(blender_path: str | None = None, packages: List[str] | None = None) -> None:
    """Install ``packages`` (default: BLENDER_DEPS) into Blender's bundled Python."""
    blender = _resolve_blender(blender_path)
    pkgs = packages if packages is not None else BLENDER_DEPS

    blender_python = _find_blender_python(blender)
    print(f"[install-deps] Blender python: {blender_python}")
    print(f"[install-deps] installing {len(pkgs)} packages: {pkgs}")

    cmd = [blender_python, "-m", "pip", "install", "--user", "--upgrade", *pkgs]
    print(f"[install-deps] running: {' '.join(shlex.quote(c) for c in cmd)}")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        print(f"[install-deps] pip install exited with code {proc.returncode}", file=sys.stderr)
        sys.exit(proc.returncode)

    # Sanity import check.
    print("[install-deps] verifying imports...")
    check_cmd = [
        blender_python,
        "-c",
        "; ".join(f"import {pkg.replace('-', '_')}" for pkg in pkgs)
        + "; print('all imports ok')",
    ]
    proc = subprocess.run(check_cmd, check=False)
    if proc.returncode != 0:
        print("[install-deps] import check failed", file=sys.stderr)
        sys.exit(proc.returncode)
    print("[install-deps] success")
