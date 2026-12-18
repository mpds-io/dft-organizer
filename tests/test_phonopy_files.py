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


def test_placeholder_species_require_a_matching_structure():
    from ase import Atoms
    from phonopy.structure.atoms import PhonopyAtoms
    from dft_organizer.phonopy_files import _identity

    unit = PhonopyAtoms(
        symbols=["H", "He"],
        masses=[69.723, 74.9216],
        cell=np.eye(3) * 5,
        scaled_positions=[[0, 0, 0], [0.25, 0.25, 0.25]],
    )
    with pytest.raises(ValueError, match="Placeholder"):
        _identity(unit, unit, [])
    atoms = Atoms("GaAs", cell=unit.cell, positions=unit.positions, pbc=True)
    atoms.positions[0, 0] += 0.01
    assert _identity(unit, unit, [("fleur", atoms[::-1], "inp.xml")]) == (
        "GaAs",
        "matched_dft_structure",
        "fleur",
    )
    atoms.positions[1, 0] += 0.1
    with pytest.raises(ValueError, match="Placeholder"):
        _identity(unit, unit, [("fleur", atoms, "inp.xml")])


def test_combined_file_scan_keeps_original_symmetry_and_single_uuid(tmp_path):
    root = tmp_path / "dft"
    root.mkdir()
    folder = tmp_path / "other" / "aa" / "bb" / "cccc-1111-2222-3333-444444444444"
    folder.parent.mkdir(parents=True)
    path = make_pair(folder)
    y = path.with_name("phonopy.yaml")
    data = yaml.safe_load(y.read_text())
    # Small relaxation noise in TaP breaks the screw symmetry at 1e-5 Å.
    sites = [
        [0.5, 0.5, 0.99975162],
        [0.5, 0, 0.24974863],
        [0, 0, 0.49975064],
        [0, 0.5, 0.74975364],
        [0, 0, 0.91624433],
        [0, 0.5, 0.16624300],
        [0.5, 0.5, 0.41625341],
        [0.5, 0, 0.66625474],
    ]
    data["unit_cell"] = {
        "lattice": np.diag([3.32668, 3.32668, 11.52649]).tolist(),
        "points": [
            dict(
                symbol="Ta" if i < 4 else "P",
                mass=180.948 if i < 4 else 30.974,
                coordinates=xyz,
            )
            for i, xyz in enumerate(sites)
        ],
    }
    data["supercell_matrix"] = np.eye(3, dtype=int).tolist()
    with h5py.File(path, "w") as h:
        h["force_constants"] = np.einsum("ij,kl->ijkl", np.eye(8), np.eye(3))
    data["space_group"] = {"number": 25}
    y.write_text(yaml.safe_dump(data))
    out = tmp_path / "reports"
    result = CliRunner().invoke(
        cli,
        [
            "--path",
            str(root),
            "--combined",
            "--no-aiida",
            "--phonon-path",
            str(tmp_path / "other"),
            "--output-dir",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.exception
    with next(out.glob("summary_*.csv")).open() as stream:
        (row,) = csv.DictReader(stream)
    assert row["space_group"] == "109"
    assert row["pearson"] == "tI8"
    assert row["yaml_space_group"] == "25"
    assert row["match_uuid"] == "aabbcccc-1111-2222-3333-444444444444"


def test_file_thermodynamics_matches_custom_integration():
    pytest.importorskip("ab_initio_calculations")
    from dft_organizer.phonopy_files import _thermal_properties
    from dft_organizer.phonon_utils import integrate_frequencies

    mesh = np.array([[-5.0, 0.0, 200.0], [50.0, 125.0, 300.0]])
    expected = integrate_frequencies(mesh)
    for name, value in _thermal_properties(mesh).items():
        if name != "t_eval":
            assert value == pytest.approx(expected[name], rel=1e-9)
