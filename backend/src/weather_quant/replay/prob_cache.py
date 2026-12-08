"""Persistent compressed disk probability cache for fast and brain-only Experiment Replays."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from weather_quant.domain.models import EventProbabilitySnapshot, ModelVersionRecord

DEFAULT_PROB_CACHE_DIR = Path("data") / "cache" / "replay_probs"


def model_config_fingerprint(model_rec: ModelVersionRecord) -> str:
    """Return a stable 12-char SHA-256 fingerprint of *model_rec* version + config."""
    cfg = {k: v for k, v in (model_rec.config_json or {}).items() if k != "ui_hidden"}
    payload = {
        "model_version": model_rec.model_version,
        "model_type": model_rec.model_type,
        "feature_schema_hash": model_rec.feature_schema_hash,
        "config_json": cfg,
    }
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def _serialize_key(key: tuple[Any, ...]) -> str:
    parts: list[str] = []
    for item in key:
        if hasattr(item, "isoformat"):
            parts.append(item.isoformat())
        else:
            parts.append(str(item))
    return "|".join(parts)


class DiskProbabilityCache:
    """Dict-like probability cache backed by a gzipped JSON file under ``data/cache/replay_probs``."""

    def __init__(
        self,
        model_rec: ModelVersionRecord,
        *,
        cache_dir: Path | str = DEFAULT_PROB_CACHE_DIR,
    ) -> None:
        safe_ver = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in model_rec.model_version)
        fp = model_config_fingerprint(model_rec)
        self.cache_dir = Path(cache_dir)
        self.cache_path = self.cache_dir / f"{safe_ver}_{fp}.json.gz"
        self._store: dict[str, EventProbabilitySnapshot] = {}
        self._dirty = False

    def load(self) -> int:
        """Load cached EventProbabilitySnapshots from disk if present. Never raises on corruption."""
        if not self.cache_path.exists():
            return 0
        try:
            with gzip.open(self.cache_path, "rt", encoding="utf-8") as fh:
                raw = json.load(fh)
            if not isinstance(raw, dict):
                return 0
            loaded = 0
            for k, val in raw.items():
                try:
                    self._store[str(k)] = EventProbabilitySnapshot.model_validate(val)
                    loaded += 1
                except Exception:
                    continue
            return loaded
        except Exception:
            return 0

    def flush(self) -> None:
        """Atomically persist new probability entries to disk if modified."""
        if not self._dirty:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_suffix(f".tmp.{os.getpid()}.gz")
        payload = {k: v.model_dump(mode="json") for k, v in self._store.items()}
        try:
            with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=3) as fh:
                json.dump(payload, fh, separators=(",", ":"))
            os.replace(tmp_path, self.cache_path)
            self._dirty = False
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass

    def __contains__(self, key: tuple[Any, ...]) -> bool:
        return _serialize_key(key) in self._store

    def __getitem__(self, key: tuple[Any, ...]) -> EventProbabilitySnapshot:
        return self._store[_serialize_key(key)]

    def __setitem__(self, key: tuple[Any, ...], value: EventProbabilitySnapshot) -> None:
        self._store[_serialize_key(key)] = value
        self._dirty = True

    def get(
        self,
        key: tuple[Any, ...],
        default: EventProbabilitySnapshot | None = None,
    ) -> EventProbabilitySnapshot | None:
        return self._store.get(_serialize_key(key), default)

    def __len__(self) -> int:
        return len(self._store)
