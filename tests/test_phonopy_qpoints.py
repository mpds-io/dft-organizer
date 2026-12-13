import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from click.testing import CliRunner

from dft_organizer.cli.report_cli import cli
from dft_organizer.phonopy_qpoints import cell_volume, find_calculation, parse_qpoints

FIXTURES = Path(__file__).parent / "fixtures"
SI = {"chemical_formula": "Si", "engine": "abacus", "exit_status": 0, "output_path": "a", "calc_date": "2026-11-01 00:00:00"}


def silicon_cell(volume_factor=1):
    """Cell parameters of the silicon fixture multiplied by ``volume_factor``."""
    cell = np.array([[0, 2.7401, 2.7401], [2.7401, 0, 2.7401], [2.7401, 2.7401, 0]])
    return cell * volume_factor ** (1 / 3)


def qpoints_text(cell):
    reciprocal = np.linalg.inv(cell).T
    return yaml.safe_dump({
        "nqpoint": 1,
        "natom": 2,
        "reciprocal_lattice": reciprocal.tolist(),
        "phonon": [{"q-position": [0, 0, 0], "distance": 0.0, "band": [{"#": 1, "frequency": 15.5}, {"#": 2, "frequency": -0.4}]}],
    })


def silicon_row(cell):
    from ase.geometry import cell_to_cellpar

    return {**SI, **dict(zip(("a", "b", "c", "alpha", "beta", "gamma"), cell_to_cellpar(cell).tolist()))}


def test_parse_qpoints_of_a_real_phonopy_file():
    parsed = parse_qpoints(FIXTURES / "phonopy" / "qpoints_Cu2O.yaml")

    assert parsed["phonon_modes_count"] == 18
    assert parsed["phonon_n_imag"] == 3
    assert parsed["primitive_volume"] == pytest.approx(122.29, abs=0.01)
    assert parse_qpoints(FIXTURES / "phonopy" / "missing.yaml") is None


def test_calculation_is_identified_by_a_compatible_cell():
    primitive_volume = 41.146
    unit = silicon_row(silicon_cell())
    supercell = silicon_row(silicon_cell(8))

    assert cell_volume(unit) == pytest.approx(primitive_volume, abs=0.01)
    calculation, message = find_calculation([unit, supercell], primitive_volume)
    assert message is None
    assert calculation is unit

    _, message = find_calculation([silicon_row(silicon_cell(1.1))], primitive_volume)
    assert message == "No calculation with a cell that is a multiple of the Phonopy primitive cell was found"
    _, message = find_calculation([{**unit, "exit_status": 1}], primitive_volume)
    assert message == "The calculations with a matching cell did not finish successfully"
    _, message = find_calculation([unit, {**supercell, "chemical_formula": "Ge"}], primitive_volume)
    assert message == "Different calculations match the Phonopy primitive cell"
    _, message = find_calculation([unit], None)
    assert "could not be read" in message


def test_qpoints_are_reported_with_the_next_calculation(tmp_path):
    data = tmp_path / "calculations"
    relax = data / "relax"
    relax.mkdir(parents=True)
    for name in ("running_cell-relax.log", "STRU_ION_D"):
        shutil.copy(FIXTURES / "abacus" / "relax_v310" / name, relax / name)
    (data / "PhonopyCalculation").mkdir()
    (data / "PhonopyCalculation" / "qpoints.yaml").write_text(qpoints_text(silicon_cell()))
    (data / "other").mkdir()
    (data / "other" / "qpoints.yaml").write_text(qpoints_text(silicon_cell(2.5)))
    output = tmp_path / "reports"

    result = CliRunner().invoke(cli, ["--path", str(data), "--engine", "abacus", "--calc-type", "phonon", "--output-dir", str(output)])

    assert result.exit_code == 0, (result.output, result.exception)
    rows = json.loads(next(output.glob("summary_*.json")).read_text())
    unlinked, linked = sorted(rows, key=lambda row: row["chemical_formula"] or "")
    assert unlinked["chemical_formula"] is None
    assert unlinked["has_phonons"] is True
    assert linked["chemical_formula"] == "Si"
    assert linked["engine"] == "abacus"
    assert linked["linked_output_path"] == str(relax / "running_cell-relax.log")
    assert linked["phonon_modes_count"] == 2
    assert linked["phonon_n_imag"] == 1
    report = next(output.glob("report_phonopy_*.txt")).read_text()
    assert str(data / "other" / "qpoints.yaml") in report
    lines = next(output.glob("phonon_summary_*.csv")).read_text().splitlines()
    assert len(lines) == 3
