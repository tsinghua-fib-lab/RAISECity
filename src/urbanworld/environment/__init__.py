"""Environment generation: roads, land parcels, vegetation.

Optional sub-package, parallel to the building pipeline (stages 0-5).
Install with::

    uv sync --extra env             # all three
    uv sync --extra env-road        # roads only
    uv sync --extra env-parcel      # parcels only
    uv sync --extra env-tree        # trees only

Each sub-module exposes a ``run(...)`` entry point used by the
``urbanworld env`` CLI group.
"""
