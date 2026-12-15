import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from click.testing import CliRunner

from dft_organizer.abacus_parser import read_structure
from dft_organizer.cli.report_cli import cli
from dft_organizer.phonopy_qpoints import (
    cell_volume,
    find_calculation,
    parse_qpoints,
    qpoints_summary,
)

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
    _, message = find_calculation([{**unit, "calc_type": "optimise", "exit_status": 1}], primitive_volume)
    assert message == "The relaxation with a matching cell did not finish successfully"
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


def test_qpoints_with_a_broken_entry_are_rejected(tmp_path):
    broken = tmp_path / "qpoints.yaml"
    broken.write_text(
        "nqpoint: 1\nnatom: 2\nreciprocal_lattice:\n- [0.1, 0.0, 0.0]\n- [0.0, 0.1, 0.0]\n- [0.0, 0.0, 0.1]\n"
        "phonon:\n- q-position: [0, 0, 0]\n  band:\n  - frequency: 15.5\n  - mode: 2\n"
    )
    assert parse_qpoints(broken) is None
    broken.write_text(
        "nqpoint: 1\nnatom: 2\nreciprocal_lattice:\n- [0.1, 0.0, 0.0]\n- [0.0, 0.1, 0.0]\n- [0.0, 0.0, 0.1]\n"
        "phonon:\n- q-position: [0, 0]\n  band:\n  - frequency: 15.5\n"
    )
    assert parse_qpoints(broken) is None


def test_relaxation_is_the_preferred_attribution():
    failed_relaxation = {**silicon_row(silicon_cell()), "calc_type": "optimise", "exit_status": 1}
    forces = {**silicon_row(silicon_cell()), "calc_type": "scf", "exit_status": 0, "output_path": "b"}
    volume = cell_volume(silicon_row(silicon_cell()))

    calculation, message = find_calculation([failed_relaxation, forces], volume)
    assert calculation is None
    assert message == "The relaxation with a matching cell did not finish successfully"

    converged = {**silicon_row(silicon_cell()), "calc_type": "optimise", "exit_status": 0, "output_path": "c"}
    calculation, message = find_calculation([forces, converged], volume)
    assert message is None
    assert calculation is converged

    calculation, message = find_calculation([forces], volume)
    assert message is None
    assert calculation is forces

    failed_without_structure = {"calc_type": "optimise", "exit_status": 1, "output_path": "r"}
    calculation, message = find_calculation([failed_without_structure, forces], volume)
    assert calculation is None
    assert message == "The relaxation with a matching cell did not finish successfully"


def test_optimise_link_confidence(tmp_path):
    yaml_path = tmp_path / "qpoints.yaml"
    yaml_path.write_text(qpoints_text(silicon_cell()))
    optimise = {**silicon_row(silicon_cell()), "calc_type": "optimise", "exit_status": 0, "output_path": "r"}
    scf = {**silicon_row(silicon_cell()), "calc_type": "scf", "exit_status": 0, "output_path": "b"}

    row = qpoints_summary(yaml_path, [optimise])
    assert row["optimise_link_confirmed"] is False
    assert row["geometry_matched"] is True

    # matched through formula and volume only: the link to an optimization
    # stays unconfirmed
    row = qpoints_summary(yaml_path, [scf])
    assert row["optimise_link_confirmed"] is False
    assert row["geometry_matched"] is True

    row = qpoints_summary(yaml_path, [])
    assert row["optimise_link_confirmed"] is None
    assert row["geometry_matched"] is None
    assert row["exit_status"] == 0


@pytest.mark.parametrize("exit_status", [0, None])
def test_scaled_cell_stays_unconfirmed(tmp_path, exit_status):
    stretched = silicon_cell() * 2
    optimise = {
        **silicon_row(stretched),
        "calc_type": "optimise",
        "exit_status": exit_status,
        "output_path": "r",
    }
    yaml_path = tmp_path / "qpoints.yaml"
    yaml_path.write_text(qpoints_text(silicon_cell()))

    row = qpoints_summary(yaml_path, [optimise])
    assert row["linked_output_path"] == "r"
    assert row["geometry_matched"] is True
    assert row["optimise_link_confirmed"] is False


@pytest.mark.parametrize(
    "offset, scale, repeat, expected",
    [(0.0, 1, 1, True), (0.0, 1, 2, True), (0.03, 1, 1, False), (0.0, 2, 1, False)],
)
def test_confirming_an_optimization_requires_matching_atomic_sites(
    tmp_path, offset, scale, repeat, expected
):
    atoms = read_structure(FIXTURES / "abacus" / "relax_v310" / "STRU_ION_D")
    cell = atoms.cell.array
    sites = atoms.get_scaled_positions().tolist()
    yaml_path = tmp_path / "qpoints.yaml"
    yaml_path.write_text(qpoints_text(cell))
    yaml_path.with_name("phonopy.yaml").write_text(yaml.safe_dump({
        "primitive_cell": {
            "lattice": cell.tolist(),
            "points": [{"symbol": "Si", "coordinates": site} for site in sites],
        },
    }))
    atoms.positions[1, 0] += offset
    atoms.set_cell(atoms.cell * scale, scale_atoms=True)
    atoms = atoms.repeat(repeat)
    optimise = {
        **silicon_row(atoms.cell.array),
        "cell": atoms.cell.array.tolist(),
        "positions": atoms.positions.tolist(),
        "numbers": atoms.numbers.tolist(),
        "calc_type": "optimise",
    }

    row = qpoints_summary(yaml_path, [optimise])
    assert row["geometry_matched"] is True
    assert row["optimise_link_confirmed"] is expected
    row = qpoints_summary(yaml_path, [{**optimise, "exit_status": None}])
    assert row["optimise_link_confirmed"] is False


def test_cross_engine_match_is_rejected(tmp_path):
    # An accidental volume match with a calculation of another engine must
    # not attribute the q-points
    unit = silicon_row(silicon_cell())
    foreign = {**unit, "engine": "crystal", "calc_type": "optimise", "exit_status": 0, "output_path": "c"}
    abacus = {**unit, "engine": "abacus", "calc_type": "scf", "exit_status": 0, "output_path": "a"}
    volume = cell_volume(unit)

    calculation, message = find_calculation([abacus, foreign], volume)
    assert calculation is None
    assert message == "Calculations of different engines match the Phonopy primitive cell"


def test_volume_match_with_a_different_shape_stays_unconfirmed(tmp_path):
    # Same volume, different cell shape: the volume match is a presumed
    # binding only, the link to the optimization is not confirmed
    cell = silicon_cell()
    stretched = cell * np.array([[1.2, 1.2, 1.2], [1.2, 1.2, 1.2], [(1 / 1.44), (1 / 1.44), (1 / 1.44)]])
    assert cell_volume(silicon_row(stretched)) == pytest.approx(cell_volume(silicon_row(cell)), rel=0.001)
    optimise = {
        **silicon_row(stretched),
        "calc_type": "optimise",
        "exit_status": 0,
        "output_path": "r",
    }
    yaml_path = tmp_path / "qpoints.yaml"
    yaml_path.write_text(qpoints_text(cell))

    row = qpoints_summary(yaml_path, [optimise])
    assert row["engine"] == "abacus"
    assert row["optimise_link_confirmed"] is False


def test_failed_relaxation_keeps_the_q_points_unattributed(tmp_path):
    data = tmp_path / "calculations"
    relax = data / "relax"
    relax.mkdir(parents=True)
    (relax / "running_cell-relax.log").write_text(
        "ABACUS v3.11.0\n"
        " --> #ION MOVE# 1  #ELEC ITER# 4\n"
        " #SCF IS CONVERGED#\n"
        " Relaxation is not converged after reaching relax_nmax!\n"
        " !FINAL_ETOT_IS -1.0 eV\n"
    )
    shutil.copy(FIXTURES / "abacus" / "scf" / "STRU", relax / "STRU_FINAL")
    scf = data / "forces"
    scf.mkdir()
    shutil.copy(FIXTURES / "abacus" / "scf" / "running_scf.log", scf / "running_scf.log")
    shutil.copy(FIXTURES / "abacus" / "scf" / "STRU", scf / "STRU")
    phonopy = data / "PhonopyCalculation"
    phonopy.mkdir()
    fixture_cell = read_structure(FIXTURES / "abacus" / "scf" / "STRU").cell.array
    (phonopy / "qpoints.yaml").write_text(qpoints_text(fixture_cell))
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli, ["--path", str(data), "--engine", "abacus", "--skip-errors", "--output-dir", str(output)]
    )

    assert result.exit_code == 0, (result.output, result.exception)
    rows = json.loads(next(output.glob("summary_*.json")).read_text())
    phonon = next(row for row in rows if row["calc_type"] == "phonon")
    assert phonon["chemical_formula"] is None
    assert phonon["exit_status"] == 0
    assert phonon["exit_message"] == "The relaxation with a matching cell did not finish successfully"
    csv_lines = next(output.glob("summary_*.csv")).read_text().splitlines()
    assert len(csv_lines) == 2
    report = next(output.glob("report_phonopy_*.txt")).read_text()
    assert "did not finish successfully" in report
