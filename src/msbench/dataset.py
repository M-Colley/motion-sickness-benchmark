"""Dataset plug-in interface, discovery, and cached downloads.

Adding a dataset
----------------
1. Subclass ``Dataset``, fill in ``info`` and ``files``, and implement
   ``load`` so that it yields ``Session`` objects.
2. Expose the class through an entry point in the ``msbench.datasets`` group
   of your package, or call ``register_dataset`` at import time.

Raw files are never bundled. They are downloaded from the original repository
on first use, verified against a SHA-256 checksum, and cached.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from importlib.metadata import entry_points
from pathlib import Path

import pooch

from .schema import DatasetInfo, Session

ENTRY_POINT_GROUP = "msbench.datasets"
_EXTRA: dict[str, type[Dataset]] = {}


def cache_dir() -> Path:
    """Download cache. Override with the ``MSBENCH_DATA`` environment variable."""
    return Path(os.environ.get("MSBENCH_DATA", pooch.os_cache("msbench")))


@dataclass(frozen=True)
class RemoteFile:
    """One file of a dataset at its original location."""

    name: str
    url: str
    sha256: str


class Dataset(ABC):
    """Base class of dataset plug-ins."""

    info: DatasetInfo
    files: tuple[RemoteFile, ...] = ()

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else cache_dir() / self.info.id

    def fetch(self) -> dict[str, Path]:
        """Download missing files, verify checksums, and return their local paths."""
        cache = pooch.create(
            path=self.root,
            base_url="",
            registry={f.name: f"sha256:{f.sha256}" for f in self.files},
            urls={f.name: f.url for f in self.files},
            retry_if_failed=5,  # data archives sometimes answer with a server error
        )
        return {f.name: Path(cache.fetch(f.name)) for f in self.files}

    @abstractmethod
    def load(self) -> Iterator[Session]:
        """Yield every session of the dataset in the common schema."""

    @cached_property
    def sessions(self) -> list[Session]:
        return list(self.load())

    def participants(self) -> list[str]:
        return sorted({s.participant for s in self.sessions})


def register_dataset(cls: type[Dataset]) -> type[Dataset]:
    """Register a dataset class without an entry point (scripts, notebooks, tests)."""
    _EXTRA[cls.info.id] = cls
    return cls


def available_datasets() -> dict[str, type[Dataset]]:
    """All dataset classes found through entry points or ``register_dataset``."""
    found: dict[str, type[Dataset]] = {}
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        try:
            found[ep.name] = ep.load()
        except Exception as err:  # a broken third-party plug-in must not break the rest
            import warnings

            warnings.warn(f"dataset plug-in {ep.name!r} failed to load: {err}", stacklevel=2)
    found.update(_EXTRA)
    return dict(sorted(found.items()))


def get_dataset(name: str, root: Path | None = None) -> Dataset:
    classes = available_datasets()
    if name not in classes:
        raise KeyError(f"unknown dataset {name!r}; available: {list(classes)}")
    return classes[name](root)
