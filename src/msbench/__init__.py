"""Open benchmark of motion sickness models on plug-in datasets."""

from .dataset import (
    Dataset,
    RemoteFile,
    available_datasets,
    cache_dir,
    get_dataset,
    register_dataset,
)
from .schema import DatasetInfo, Features, Ratings, Session

__version__ = "0.1.0"

__all__ = [
    "Dataset",
    "DatasetInfo",
    "Features",
    "Ratings",
    "RemoteFile",
    "Session",
    "__version__",
    "available_datasets",
    "cache_dir",
    "get_dataset",
    "register_dataset",
]
