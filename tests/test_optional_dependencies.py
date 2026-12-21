import subprocess
import sys


def test_base_imports_and_errors_without_optional_packages():
    # Use a fresh interpreter so earlier tests cannot preload the parsers.
    subprocess.run(
        [sys.executable, "-c", """
import sys
class BlockOptionalPackages:
    def find_spec(self, fullname, path, target=None):
        if fullname in {"aiida_abacus", "ab_initio_calculations"}:
            raise ModuleNotFoundError(name=fullname)

sys.meta_path.insert(0, BlockOptionalPackages())

import numpy as np
from dft_organizer.phonon_utils import integrate_frequencies
from dft_organizer.archive import archive_and_save
from dft_organizer.cli.report_cli import cli
from dft_organizer.abacus_parser import parse_abacus_log

try:
    parse_abacus_log("", "scf")
except ImportError as exc:
    assert ".[abacus]" in str(exc)
    assert "aiida-penteract" in str(exc)
    assert "3.10" in str(exc)
else:
    raise AssertionError("Expected missing ABACUS dependency")

try:
    integrate_frequencies(np.ones((1, 3)))
except ImportError as exc:
    assert ".[phonons]" in str(exc)
    assert "3.11" in str(exc)
else:
    raise AssertionError("Expected missing thermodynamics dependency")
"""],
        check=True,
    )


def test_penteract_is_exclusive_to_abacus_extra():
    from pathlib import Path

    import pytest
    from packaging.requirements import Requirement

    tomllib = pytest.importorskip("tomllib")
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    groups = {"base": project["dependencies"], **project["optional-dependencies"]}
    private = [
        (group, req.name)
        for group, dependencies in groups.items()
        for req in map(Requirement, dependencies)
        if req.name in {"aiida-abacus", "aiida-penteract"} or "bitbucket.org" in (req.url or "")
    ]
    assert private == [("abacus", "aiida-penteract")]
