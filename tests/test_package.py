"""Package metadata."""

import tomllib
from pathlib import Path

from mrisegmentation import __version__


def test_package_version_equals_pyproject():
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    assert tomllib.loads(pyproject.read_text())["project"]["version"] == __version__
