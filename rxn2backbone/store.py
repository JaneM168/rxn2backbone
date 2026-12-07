"""Content-addressed cache for the durable stages.

Stages 00-02 are chemistry. A verified saddle point does not go stale when a
generative model is replaced, and it is reusable by every campaign that ever
touches the same reaction -- so it is computed once, keyed by its inputs, and
kept. Stages 03-04 are bound to whichever model is current and are rebuilt
rather than cached.

The key is a hash of the canonical inputs, so an entry can never be silently
reused for a different question.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from typing import Any, Callable

from .types import TSRecord, _encode


class Store:
    """A directory of JSON records addressed by the hash of their inputs."""

    def __init__(self, root: str) -> None:
        self.root = root
        os.makedirs(self.root, exist_ok=True)

    @staticmethod
    def key(*parts: Any) -> str:
        canonical = json.dumps(parts, sort_keys=True, default=_encode, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def _path(self, namespace: str, key: str) -> str:
        directory = os.path.join(self.root, namespace)
        os.makedirs(directory, exist_ok=True)
        return os.path.join(directory, f"{key}.json")

    def get(self, namespace: str, key: str) -> dict | None:
        path = self._path(namespace, key)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def put(self, namespace: str, key: str, record: Any) -> str:
        path = self._path(namespace, key)
        payload = record if isinstance(record, dict) else asdict(record)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, default=_encode, indent=2, sort_keys=True)
        return path

    def cached(self, namespace: str, key: str, compute: Callable[[], Any]) -> tuple[Any, bool]:
        """Return (record_dict, was_cached)."""
        hit = self.get(namespace, key)
        if hit is not None:
            return hit, True
        value = compute()
        self.put(namespace, key, value)
        return (value if isinstance(value, dict) else asdict(value)), False

    def stats(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for namespace in sorted(os.listdir(self.root)):
            directory = os.path.join(self.root, namespace)
            if os.path.isdir(directory):
                out[namespace] = len([f for f in os.listdir(directory) if f.endswith(".json")])
        return out


def ts_record_key(mechanism_id: str, step_index: int, method: str, reaction: str) -> str:
    """Key for a TS record. Method is part of the key.

    Two functionals give two different saddle points, and the spread between
    them is the uncertainty on the design -- so they must not collide.
    """
    return Store.key("ts", reaction, mechanism_id, step_index, method)


def load_ts_record(data: dict) -> TSRecord:
    return TSRecord(
        mechanism_id=data["mechanism_id"],
        step_index=data["step_index"],
        rate_determining=data["rate_determining"],
        geometry=[(el, tuple(xyz)) for el, xyz in data["geometry"]],
        imaginary_modes=data["imaginary_modes"],
        irc_verified=data["irc_verified"],
        delta_mu=tuple(data["delta_mu"]),
        geom_uncertainty=data["geom_uncertainty"],
        barrier=data["barrier"],
        barrier_error=data["barrier_error"],
        bond_orders=data.get("bond_orders", {}),
        method=data.get("method", "unspecified"),
    )
