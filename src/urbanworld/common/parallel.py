"""Parallel processing utilities and directory enumeration."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from tqdm import tqdm


def iter_building_dirs(obj_save_path: str, *, require_meta: bool = False) -> list[str]:
    """Return sorted list of building subdirectory paths under *obj_save_path*.

    Args:
        obj_save_path: Root directory containing per-building subdirectories.
        require_meta: If True, only include dirs that contain ``meta_info.json``.
    """
    root = Path(obj_save_path)
    if not root.is_dir():
        return []

    dirs = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        if require_meta and not (entry / "meta_info.json").exists():
            continue
        dirs.append(str(entry))
    return dirs


def run_parallel(
    fn: Callable[..., Any],
    items: Iterable[Any],
    *,
    max_workers: int = 16,
    desc: str = "Processing",
    total: Optional[int] = None,
) -> list[Any]:
    """Run *fn* on each item in *items* using a thread pool with tqdm progress.

    Args:
        fn: Callable that takes a single item and returns a result.
        items: Iterable of items to process.
        max_workers: Maximum number of threads.
        desc: Progress bar description.
        total: Total count (for progress bar). If None, tries ``len(items)``.

    Returns:
        List of results (in completion order, not submission order).
    """
    items_list = list(items)
    if total is None:
        total = len(items_list)

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(fn, item) for item in items_list]
        for future in tqdm(as_completed(futures), total=total, desc=desc):
            try:
                results.append(future.result())
            except Exception as e:
                print(f"Task failed: {e}")
                results.append(None)
    return results
