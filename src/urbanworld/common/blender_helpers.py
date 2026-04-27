"""Blender import/export helpers (conditional bpy import).

This module is used both:
- Inside Blender scripts (where ``bpy`` is available)
- As part of the pip-installed package (where ``bpy`` is NOT available)

All functions that use ``bpy`` are guarded and will raise ``RuntimeError``
if called outside Blender.
"""

from __future__ import annotations

from typing import Any

try:
    import bpy  # type: ignore[import-untyped]

    _HAS_BPY = True
except ImportError:
    bpy = None  # type: ignore[assignment]
    _HAS_BPY = False


def _require_bpy() -> None:
    if not _HAS_BPY:
        raise RuntimeError(
            "This function requires bpy (Blender Python). "
            "It must be run inside Blender, not from a regular Python environment."
        )


# ---------------------------------------------------------------------------
# Safe import functions (deduplicated from 7 files)
# ---------------------------------------------------------------------------


def import_obj_safe(filepath: str, name_prefix: str) -> list[Any]:
    """Import an OBJ file into the current Blender scene.

    Returns a list of imported MESH objects. Cube placeholder objects are removed.
    """
    _require_bpy()
    import os

    if not os.path.exists(filepath):
        print(f"Warning: file does not exist {filepath}")
        return []

    objects_before = set(bpy.data.objects)
    try:
        bpy.ops.import_scene.obj(filepath=filepath)
    except Exception as e:
        print(f"Error: cannot import {filepath}: {e}")
        return []

    new_objects = list(set(bpy.data.objects) - objects_before)

    mesh_objects = []
    cube_objects = []
    for obj in new_objects:
        if obj.type == "MESH":
            if obj.name.startswith("Cube"):
                cube_objects.append(obj)
            else:
                mesh_objects.append(obj)

    for cube_obj in cube_objects:
        bpy.data.objects.remove(cube_obj, do_unlink=True)

    for i, obj in enumerate(mesh_objects):
        obj.name = f"{name_prefix}_{i}" if len(mesh_objects) > 1 else name_prefix

    return mesh_objects


def import_gltf_safe(filepath: str, name_prefix: str) -> list[Any]:
    """Import a GLTF/GLB file into the current Blender scene."""
    _require_bpy()
    import os

    if not os.path.exists(filepath):
        print(f"Warning: file does not exist {filepath}")
        return []

    objects_before = set(bpy.data.objects)
    try:
        bpy.ops.import_scene.gltf(filepath=filepath)
    except Exception as e:
        print(f"Error: cannot import {filepath}: {e}")
        return []

    new_objects = list(set(bpy.data.objects) - objects_before)
    mesh_objects = [obj for obj in new_objects if obj.type == "MESH"]

    for i, obj in enumerate(mesh_objects):
        obj.name = f"{name_prefix}_{i}" if len(mesh_objects) > 1 else name_prefix

    return mesh_objects


def import_model_safe(filepath: str, name_prefix: str) -> list[Any]:
    """Import a model file (OBJ or GLTF/GLB) based on its extension."""
    import os

    _, ext = os.path.splitext(filepath.lower())
    if ext == ".obj":
        return import_obj_safe(filepath, name_prefix)
    elif ext in (".gltf", ".glb"):
        return import_gltf_safe(filepath, name_prefix)
    else:
        print(f"Warning: unsupported file format {ext}")
        return []


def clear_scene() -> None:
    """Remove all objects, materials, textures and images from the Blender scene."""
    _require_bpy()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for material in bpy.data.materials:
        bpy.data.materials.remove(material)
    for texture in bpy.data.textures:
        bpy.data.textures.remove(texture)
    for image in bpy.data.images:
        bpy.data.images.remove(image)
