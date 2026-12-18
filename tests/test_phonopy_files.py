import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from click.testing import CliRunner

from dft_organizer.cli.report_cli import cli
from dft_organizer.reporting import scan_calculations

h5py = pytest.importorskip("h5py")
pytest.importorskip("phonopy")


def make_pair(directory: Path, compact=True):
    directory.mkdir()
    data = {
        "unit_cell": {
            "lattice": (np.eye(3) * 4).tolist(),
            "points": [{"symbol": "Si", "mass": 28.085, "coordinates": [0, 0, 0]}],
        },
        "supercell_matrix": np.diag([2, 1, 1]).tolist(),
        "primitive_matrix": np.eye(3).tolist(),
        "physical_unit": {"force_constants": "eV/angstrom^2"},
    }
    (directory / "phonopy.yaml").write_text(yaml.safe_dump(data))
    path = directory / "force_constants.hdf5"
    fc = np.array([[np.eye(3), -np.eye(3)], [-np.eye(3), np.eye(3)]])
    with h5py.File(path, "w") as h:
        h["force_constants"] = fc[:1] if compact else fc
        if compact:
            h["p2s_map"] = [0]
    return path


def test_file_cli_matches_full_and_compact_without_aiida(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "aiida", None)
    make_pair(tmp_path / "compact")
    make_pair(tmp_path / "full", compact=False)
    output = tmp_path / "reports"
    result = CliRunner().invoke(
        cli,
        [
            "--path",
            str(tmp_path),
            "--calc-type",
            "phonon",
            "--no-aiida",
            "--skip-errors",
            "--output-dir",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.exception
    with next(output.glob("summary_*.csv")).open() as stream:
        first, second = csv.DictReader(stream)
    assert first["chemical_formula"] == "Si"
    assert first["provenance_status"] == "unverified"
    assert int(first["n_bands"]) == 3
    assert float(first["zpe_kjmol"]) > 0
    for field in ("zpe_kjmol", "n_imaginary", "cv_at_t_jkmol", "n_qpoints"):
        assert float(first[field]) == pytest.approx(float(second[field]))
    with next(output.glob("phonon_summary_*.csv")).open() as stream:
        assert len(list(csv.DictReader(stream))) == 2 * int(first["n_qpoints"]) * 3


@pytest.mark.parametrize(
    "error", ["shape", "mapping", "nonfinite", "unit", "broken", "qpoints"]
)
def test_invalid_pair_does_not_produce_modes(tmp_path, error):
    path = make_pair(tmp_path / "invalid")
    if error == "broken":
        path.write_bytes(b"truncated")
    elif error == "qpoints":
        # Explicit data has priority. Never conceal a truncated result.
        path.with_name("qpoints.yaml").write_text("phonon: []")
    else:
        with h5py.File(path, "a") as h:
            if error == "mapping":
                h["p2s_map"][0] = 1
            elif error == "shape":
                del h["force_constants"]
                h["force_constants"] = np.zeros((1, 1, 3, 3))
            elif error == "unit":
                h["physical_unit"] = [b"Ry/bohr^2"]
            else:
                h["force_constants"][0, 0, 0, 0] = np.nan
    rows, _, _, details = scan_calculations(tmp_path, verbose=False)
    assert len(rows) == 1
    assert rows[0]["exit_status"] == 1
    assert rows[0]["exit_message"]
    assert not details


def test_placeholder_elements_are_marked_as_inferred():
    from dft_organizer.phonopy_files import _formula

    assert _formula(["H", "He"], [69.723, 74.9216]) == ("GaAs", "inferred_from_masses")
    assert _formula(["H", "He"], [1.008, 4.0026])[1] == "symbols"


def test_file_thermodynamics_matches_custom_integration():
    pytest.importorskip("ab_initio_calculations")
    from dft_organizer.phonopy_files import _thermal_properties
    from dft_organizer.phonon_utils import integrate_frequencies

    mesh = np.array([[-5.0, 0.0, 200.0], [50.0, 125.0, 300.0]])
    expected = integrate_frequencies(mesh)
    for name, value in _thermal_properties(mesh).items():
        if name != "t_eval":
            assert value == pytest.approx(expected[name], rel=1e-9)
