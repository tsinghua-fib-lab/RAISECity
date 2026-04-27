"""Utility for invoking Blender scripts from the package via subprocess."""

from __future__ import annotations

import importlib.resources
import os
import subprocess
import sys
from typing import Optional


def _get_package_src_root() -> str:
    """Return the path to the urbanworld package root (for PYTHONPATH injection)."""
    # Go from urbanworld/stage0_osm/ up to src/
    pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_dir = os.path.dirname(pkg_dir)
    return src_dir


def get_blender_script(script_name: str) -> str:
    """Return the absolute path to a bundled Blender script."""
    ref = importlib.resources.files("urbanworld.blender_scripts") / script_name
    # For installed packages, we need to extract the path
    with importlib.resources.as_file(ref) as path:
        return str(path)


def run_blender_script(
    blender_path: str,
    script_name: str,
    args: list[str],
    *,
    background: bool = True,
) -> subprocess.CompletedProcess:
    """Invoke a Blender script as a subprocess.

    Args:
        blender_path: Path to the Blender executable.
        script_name: Name of the script file in ``urbanworld/blender_scripts/``.
        args: Arguments to pass to the script (after ``--``).
        background: If True, run Blender in background mode (``-b``).

    Returns:
        CompletedProcess result.
    """
    script_path = get_blender_script(script_name)

    cmd = [blender_path]
    if background:
        cmd.append("-b")
    cmd.extend(["-P", script_path, "--"])
    cmd.extend(args)

    env = {
        **os.environ,
        "URBANWORLD_PKG_PATH": _get_package_src_root(),
    }

    return subprocess.run(cmd, env=env, check=True)
