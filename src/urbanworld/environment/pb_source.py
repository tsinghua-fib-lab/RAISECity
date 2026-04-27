"""Road-network data source backed by a pycityproto ``Map`` .pb file.

This is a drop-in replacement for the MongoDB-backed ``RoadNetworkDB``
class in the original VirtualCity road generator. It exposes the same
trio of methods (``fetch_all_roads`` / ``fetch_all_junctions`` /
``fetch_lanes_batch``) returning dicts with the same shape, so the 2400
lines of geometry/material code downstream do not need to change.

Requires the ``env-road`` extra (pycityproto + protobuf)::

    uv sync --extra env-road
"""

from __future__ import annotations

from typing import Dict, Iterable, List


def _require_pycityproto():
    try:
        from pycityproto.city.map.v2 import map_pb2  # noqa: F401
        from google.protobuf.json_format import MessageToDict  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "pycityproto / protobuf not installed. "
            "Install with: pip install 'urbanworld[env-road]'"
        ) from e


class PBMapSource:
    """Read a serialized pycityproto ``Map`` and surface the legacy dict API."""

    def __init__(self, pb_path: str):
        _require_pycityproto()
        from pycityproto.city.map.v2 import map_pb2

        self._map = map_pb2.Map()
        with open(pb_path, "rb") as f:
            self._map.ParseFromString(f.read())

        # Index lanes by id for O(1) batched fetch.
        self._lanes_by_id = {lane.id: lane for lane in self._map.lanes}
        print(
            f"[pb] loaded {pb_path}: "
            f"{len(self._map.roads)} roads, "
            f"{len(self._map.junctions)} junctions, "
            f"{len(self._map.lanes)} lanes"
        )

    @staticmethod
    def _wrap(msg) -> Dict:
        """Convert a proto message into the ``{'data': {...}}`` shape used downstream."""
        from google.protobuf.json_format import MessageToDict
        return {
            "data": MessageToDict(
                msg,
                preserving_proto_field_name=True,
                including_default_value_fields=True,
            )
        }

    # ------------------------------------------------------------------
    # API matching the legacy RoadNetworkDB
    # ------------------------------------------------------------------

    def fetch_all_roads(self) -> List[Dict]:
        return [self._wrap(r) for r in self._map.roads]

    def fetch_all_junctions(self) -> List[Dict]:
        return [self._wrap(j) for j in self._map.junctions]

    def fetch_lanes_batch(self, lane_ids: Iterable[int]) -> Dict[int, Dict]:
        return {
            lid: self._wrap(self._lanes_by_id[lid])
            for lid in lane_ids
            if lid in self._lanes_by_id
        }

    def fetch_lane_by_id(self, lane_id: int) -> Dict | None:
        msg = self._lanes_by_id.get(lane_id)
        return self._wrap(msg) if msg is not None else None

    def close(self) -> None:
        pass
