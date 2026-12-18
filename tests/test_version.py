"""The version of the package matches the version of the project metadata."""

from importlib.metadata import version

import msbench


def test_version_matches_metadata():
    assert msbench.__version__ == version("motion-sickness-benchmark")
