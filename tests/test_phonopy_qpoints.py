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
    IncompleteQpointsError,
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
        "phonon": [{"q-position": [0, 0, 0], "distance": 0.0, "band": [
            {"#": 1, "frequency": 15.5}, {"#": 2, "frequency": 15.5},
            {"#": 3, "frequency": 15.5}, {"#": 4, "frequency": 0.0},
            {"#": 5, "frequency": 0.0}, {"#": 6, "frequency": -0.4},
        ]}],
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
    pytest.importorskip("aiida_abacus")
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
    assert linked["phonon_modes_count"] == 6
    assert linked["phonon_n_imag"] == 1
    report = next(output.glob("report_phonopy_*.txt")).read_text()
    assert str(data / "other" / "qpoints.yaml") in report
    lines = next(output.glob("phonon_summary_*.csv")).read_text().splitlines()
    assert len(lines) == 7


def test_qpoints_with_a_broken_entry_are_rejected(tmp_path):
    bands = "".join(f"  - frequency: {f}\n" for f in (15.5, 0.0, 0.0, 0.0, 0.0, 0.0))
    broken = tmp_path / "qpoints.yaml"
    broken.write_text(
        "nqpoint: 1\nnatom: 2\nreciprocal_lattice:\n- [0.1, 0.0, 0.0]\n- [0.0, 0.1, 0.0]\n- [0.0, 0.0, 0.1]\n"
        "phonon:\n- q-position: [0, 0, 0]\n  band:\n" + bands.replace("frequency: 15.5", "mode: 2", 1)
    )
    assert parse_qpoints(broken) is None
    broken.write_text(
        "nqpoint: 1\nnatom: 2\nreciprocal_lattice:\n- [0.1, 0.0, 0.0]\n- [0.0, 0.1, 0.0]\n- [0.0, 0.0, 0.1]\n"
        "phonon:\n- q-position: [0, 0]\n  band:\n" + bands
    )
    assert parse_qpoints(broken) is None


def test_incomplete_qpoints_are_rejected():
    # The interrupted run of the PR review: five q-points declared, one
    # present, two modes instead of the six required by two atoms
    incomplete = FIXTURES / "phonopy" / "qpoints_incomplete_Si.yaml"
    with pytest.raises(IncompleteQpointsError, match="declares 5 q-points but holds 1"):
        parse_qpoints(incomplete)
    row = qpoints_summary(incomplete, [])
    assert row["exit_status"] == 1
    assert "declares 5 q-points but holds 1" in row["exit_message"]
    assert row["has_phonons"] is False
    assert "details" not in row


def test_qpoints_with_missing_modes_are_rejected(tmp_path):
    broken = tmp_path / "qpoints.yaml"
    broken.write_text(
        "nqpoint: 1\nnatom: 2\nreciprocal_lattice:\n- [0.1, 0.0, 0.0]\n- [0.0, 0.1, 0.0]\n- [0.0, 0.0, 0.1]\n"
        "phonon:\n- q-position: [0, 0, 0]\n  band:\n  - frequency: 15.5\n  - frequency: -0.4\n"
    )
    with pytest.raises(IncompleteQpointsError, match="require 6 modes per q-point"):
        parse_qpoints(broken)
    row = qpoints_summary(broken, [])
    assert row["exit_status"] == 1
    assert "require 6 modes per q-point" in row["exit_message"]
    assert "details" not in row


@pytest.mark.parametrize("headers", [
    "nqpoint: 0\nnatom: 2",
    "nqpoint: 1\nnatom: 0",
    "nqpoint: -1\nnatom: 2",
    "nqpoint: 1\nnatom: -2",
    "natom: 2",
    "nqpoint: 1",
    "nqpoint: 1.5\nnatom: 2",
    "nqpoint: 1\nnatom: two",
])
def test_qpoints_with_unusable_headers_are_unreadable(tmp_path, headers):
    bands = "".join(f"  - frequency: {f}\n" for f in (15.5, 0.0, 0.0, 0.0, 0.0, 0.0))
    broken = tmp_path / "qpoints.yaml"
    broken.write_text(
        f"{headers}\nreciprocal_lattice:\n- [0.1, 0.0, 0.0]\n- [0.0, 0.1, 0.0]\n- [0.0, 0.0, 0.1]\n"
        "phonon:\n- q-position: [0, 0, 0]\n  band:\n" + bands
    )
    assert parse_qpoints(broken) is None
    row = qpoints_summary(broken, [])
    assert row["exit_status"] == 1
    assert row["exit_message"] == "The q-point frequencies could not be read"


@pytest.mark.parametrize("q_position", ["[.nan, 0, 0]", "[.inf, 0, 0]"])
def test_qpoints_with_a_nonfinite_position_are_unreadable(tmp_path, q_position):
    bands = "".join(f"  - frequency: {f}\n" for f in (15.5, 0.0, 0.0, 0.0, 0.0, 0.0))
    broken = tmp_path / "qpoints.yaml"
    broken.write_text(
        "nqpoint: 1\nnatom: 2\nreciprocal_lattice:\n- [0.1, 0.0, 0.0]\n- [0.0, 0.1, 0.0]\n- [0.0, 0.0, 0.1]\n"
        f"phonon:\n- q-position: {q_position}\n  band:\n" + bands
    )
    assert parse_qpoints(broken) is None


def test_qpoints_with_a_nonfinite_frequency_are_unreadable(tmp_path):
    broken = tmp_path / "qpoints.yaml"
    broken.write_text(
        "nqpoint: 1\nnatom: 2\nreciprocal_lattice:\n- [0.1, 0.0, 0.0]\n- [0.0, 0.1, 0.0]\n- [0.0, 0.0, 0.1]\n"
        "phonon:\n- q-position: [0, 0, 0]\n  band:\n"
        "  - frequency: 15.5\n  - frequency: .inf\n  - frequency: 0.0\n"
        "  - frequency: 0.0\n  - frequency: 0.0\n  - frequency: 0.0\n"
    )
    assert parse_qpoints(broken) is None


def test_incomplete_qpoints_leave_no_frequencies_behind(tmp_path):
    data = tmp_path / "calculations"
    phonopy = data / "PhonopyCalculation"
    phonopy.mkdir(parents=True)
    shutil.copy(FIXTURES / "phonopy" / "qpoints_incomplete_Si.yaml", phonopy / "qpoints.yaml")
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli, ["--path", str(data), "--skip-errors", "--output-dir", str(output)]
    )
    assert result.exit_code == 0, (result.output, result.exception)

    rows = json.loads(next(output.glob("summary_*.json")).read_text())
    assert rows[0]["exit_status"] == 1
    assert "declares 5 q-points but holds 1" in rows[0]["exit_message"]
    assert not list(output.glob("summary_*.csv"))
    assert not list(output.glob("phonon_summary_*.csv"))
    report = next(output.glob("report_phonopy_*.txt")).read_text()
    assert "declares 5 q-points but holds 1" in report

    # Without the strict filter the failed row stays in the CSV, but its
    # frequencies never reach the phonon table
    output = tmp_path / "reports_relaxed"
    result = CliRunner().invoke(
        cli, ["--path", str(data), "--no-strict-filter", "--output-dir", str(output)]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert str(phonopy / "qpoints.yaml") in next(output.glob("summary_*.csv")).read_text()
    assert not list(output.glob("phonon_summary_*.csv"))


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
    if exit_status is None:
        assert row["linked_output_path"] is None
        assert row["link_reason"] == "failed_optimization"
    else:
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
    assert row["optimise_link_confirmed"] is None
    assert row["linked_output_path"] is None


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
    pytest.importorskip("aiida_abacus")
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


def _archive_reference(directory, atoms):
    path = directory / "qpoints.yaml"
    path.write_text(qpoints_text(atoms.cell.array))
    points = [
        {"symbol": symbol, "coordinates": xyz.tolist()}
        for symbol, xyz in zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions())
    ]
    (directory / "phonopy.yaml").write_text(yaml.safe_dump({
        "primitive_cell": {"lattice": atoms.cell.array.tolist(), "points": points}
    }))
    return path


def _optimization(atoms, name="old", date="2026-01-01"):
    return {
        **silicon_row(atoms.cell.array), "cell": atoms.cell.array.tolist(),
        "positions": atoms.positions.tolist(), "numbers": atoms.numbers.tolist(),
        "calc_type": "optimise", "output_path": name, "calc_date": date,
    }


@pytest.fixture
def silicon_archive(tmp_path):
    atoms = read_structure(FIXTURES / "abacus" / "relax_v310" / "STRU_ION_D")
    return _archive_reference(tmp_path, atoms), atoms


@pytest.mark.parametrize("newer_matches", [True, False])
def test_unique_structure_match_beats_date_and_order(silicon_archive, newer_matches):
    path, atoms = silicon_archive
    other = atoms.copy()
    other.positions[1, 0] += 0.03
    old = _optimization(other if newer_matches else atoms)
    new = _optimization(atoms if newer_matches else other, "new", "2026-02-01")
    for candidates in ([old, new], [new, old]):
        row = qpoints_summary(path, candidates)
        assert row["linked_output_path"] == ("new" if newer_matches else "old")
        assert row["optimise_link_confirmed"] is True
        assert row["structure_matched"] is True
        assert row["link_reason"] == "matched"


def test_duplicate_optimizations_are_ambiguous(silicon_archive):
    path, atoms = silicon_archive
    row = qpoints_summary(path, [_optimization(atoms), _optimization(atoms, "copy")])
    assert row["linked_output_path"] is None
    assert row["optimise_link_confirmed"] is None
    assert row["link_reason"] == "ambiguous_candidates"
    assert row["exit_status"] == 0
    assert "details" not in row


@pytest.mark.parametrize("offset, expected", [(0.001, True), (0.03, False)])
def test_distorted_supercell(silicon_archive, offset, expected):
    path, atoms = silicon_archive
    repeated = atoms.repeat(2)
    repeated.positions[1, 0] += offset
    row = qpoints_summary(path, [_optimization(repeated)])
    assert row["optimise_link_confirmed"] is expected


def test_common_origin_shift_and_atom_permutation(silicon_archive):
    path, atoms = silicon_archive
    atoms.translate([0.123, 2.45, -1.32])
    row = qpoints_summary(path, [_optimization(atoms[::-1])])
    assert row["optimise_link_confirmed"] is True


def test_species_mismatch(silicon_archive):
    path, atoms = silicon_archive
    atoms[0].symbol = "Ge"
    row = qpoints_summary(path, [_optimization(atoms)])
    assert row["link_reason"] == "species_mismatch"
    assert row["provenance_status"] == "mismatch"
    assert row["structure_matched"] is False


@pytest.mark.parametrize("content", ["broken: [", "null", "primitive_cell: {}"])
def test_invalid_phonopy_preserves_frequencies(silicon_archive, content):
    path, atoms = silicon_archive
    path.with_name("phonopy.yaml").write_text(content)
    row = qpoints_summary(path, [_optimization(atoms)])
    assert row["exit_status"] == 0
    assert row["link_reason"] == "invalid_phonopy_yaml"
    assert row["optimise_link_confirmed"] is False
    assert row["details"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0.0])
def test_invalid_lattice(silicon_archive, value):
    path, atoms = silicon_archive
    data = yaml.safe_load(path.read_text())
    data["reciprocal_lattice"] = np.diag([value, 1, 1]).tolist()
    path.write_text(yaml.safe_dump(data))
    assert parse_qpoints(path) is None
    assert cell_volume(dict(_optimization(atoms), a=value)) is None


def test_missing_relaxed_structure(silicon_archive):
    path, atoms = silicon_archive
    row = qpoints_summary(path, [dict(_optimization(atoms), positions=None)])
    assert row["link_reason"] == "missing_relaxed_structure"
    assert row["structure_matched"] is None


def test_fleur_archived_relaxation(tmp_path):
    from ase.io import read
    from dft_organizer.reporting import scan_calculations

    run = tmp_path / "run"
    run.mkdir()
    phonopy = tmp_path / "phonopy"
    phonopy.mkdir()
    (run / "inp.xml").write_text('<scfLoop minDistance="0.0001"/>')
    xml = run / "out.xml"
    text = (FIXTURES / "fleur" / "out.xml").read_text().replace('l_f="F"', 'l_f="T"')
    forces = '<totalForcesOnRepresentativeAtoms units="Htr/bohr">' + "".join(
        f'<forceTotal atomType="{i}" x="0" y="0" z="0" F_x="0" F_y="0" F_z="0"/>'
        for i in (1, 2)
    ) + '</totalForcesOnRepresentativeAtoms>'
    text = text.replace("</iteration>", forces + "</iteration>")
    displacement = ("<relaxation><displacements><displace>0 0 0</displace>"
                    "<displace>0.001 0.001 0.001</displace></displacements>"
                    '<relaxation-history><step energy="-1"><posforce>0 0 0 0 0 0</posforce>'
                    "<posforce>0 0 0 0 0 0</posforce></step></relaxation-history></relaxation>")
    xml.write_text(text.replace("</fleurInput>", displacement + "</fleurInput>"))
    log = run / "out.error"
    log.write_text("Run finished successfully\nStructural relaxation: Done\n")
    atoms = read(xml, format="fleur-outxml")
    _archive_reference(phonopy, atoms)
    rows, *_ = scan_calculations(tmp_path, verbose=False)
    relaxation = next(row for row in rows if row["calc_type"] == "optimise")
    assert relaxation["positions"] == atoms.positions.tolist()
    assert relaxation["cell"] == atoms.cell.array.tolist()
    assert relaxation["numbers"] == atoms.numbers.tolist()
    assert next(row for row in rows if row["calc_type"] == "phonon")["optimise_link_confirmed"]
    log.write_text("Structural relaxation: Done\nRun finished successfully\n"
                   "Structural relaxation: new displacements generated\n")
    rows, *_ = scan_calculations(tmp_path, verbose=False)
    assert next(row for row in rows if row["calc_type"] == "phonon")["optimise_link_confirmed"] is False
    log.write_text("Structural relaxation: Done\n")
    xml.write_text(text)
    rows, *_ = scan_calculations(tmp_path, verbose=False)
    assert next(row for row in rows if row["calc_type"] == "phonon")["link_reason"] == "missing_relaxed_structure"

    atoms.write(run / "struct-relax.xsf")
    rows, *_ = scan_calculations(tmp_path, verbose=False)
    assert next(row for row in rows if row["calc_type"] == "phonon")["optimise_link_confirmed"]

    (run / "struct-relax.xsf").write_text("truncated")
    rows, *_ = scan_calculations(tmp_path, verbose=False)
    relaxation = next(row for row in rows if row["calc_type"] == "optimise")
    assert relaxation["chemical_formula"] == "Cu2O"
    assert "struct-relax.xsf" in relaxation["structure_error"]
    assert next(row for row in rows if row["calc_type"] == "phonon")["optimise_link_confirmed"] is False


def test_explicit_provenance_disambiguates_only_consistent_metadata(silicon_archive):
    path, atoms = silicon_archive
    archive = path.with_name("phonopy.yaml")
    data = yaml.safe_load(archive.read_text())
    uuid = "12007661-8ac8-40db-a81b-4a2d0b550823"
    data["provenance"] = {"optimization_uuid": uuid, "engine": "abacus", "pseudo_set": "A"}
    archive.write_text(yaml.safe_dump(data))
    first = dict(_optimization(atoms), uuid=uuid.replace("-", ""), pseudo_set="A")
    second = dict(_optimization(atoms, "copy"), uuid="52007661-8ac8-40db-a81b-4a2d0b550823")
    row = qpoints_summary(path, [first, second])
    assert row["linked_output_path"] == "old"
    assert row["provenance_confirmed"] is True
    assert row["provenance_status"] == "partial"
    first["pseudo_set"] = "B"
    row = qpoints_summary(path, [first, second])
    assert row["linked_output_path"] is None
    assert row["structure_matched"] is True
    assert row["provenance_confirmed"] is False
    assert row["provenance_status"] == "mismatch"
    del first["pseudo_set"]
    row = qpoints_summary(path, [first, second])
    assert row["linked_output_path"] is None
    assert row["provenance_status"] == "unverified"
    assert row["link_reason"] == "unverified_provenance"


def test_nonfinite_reference_and_relaxed_sites(silicon_archive):
    path, atoms = silicon_archive
    candidate = _optimization(atoms)
    candidate["positions"][0][0] = float("nan")
    assert qpoints_summary(path, [candidate])["link_reason"] == "invalid_relaxed_structure"
    archive = path.with_name("phonopy.yaml")
    data = yaml.safe_load(archive.read_text())
    data["primitive_cell"]["points"][0]["coordinates"][0] = float("inf")
    archive.write_text(yaml.safe_dump(data))
    assert qpoints_summary(path, [candidate])["link_reason"] == "invalid_phonopy_yaml"
