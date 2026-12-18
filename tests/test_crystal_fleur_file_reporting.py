import csv
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from click.testing import CliRunner

from dft_organizer.abacus_parser import read_structure
from dft_organizer.cli.report_cli import cli
from dft_organizer.crystal_parser.properties.phonon import parse_phonon_from_output
from dft_organizer.crystal_parser.summary import parse_crystal_output
from dft_organizer.fleur_parser.summary import _iteration_counts, parse_fleur_output

DATA = Path(__file__).parent / "fixtures"
CRYSTAL = DATA / "crystal"
FLEUR = DATA / "fleur"


def test_parse_crystal_converged_optimisation():
    row = parse_crystal_output(CRYSTAL / "optimise_converged_OUTPUT")

    assert row["chemical_formula"] == "Pr"
    assert row["total_energy"] == pytest.approx(-14068.503496844402)
    assert row["fermi_energy"] == pytest.approx(1.820326)
    assert row["program_finished"] is True
    assert row["scf_converged"] is True
    assert row["scf_iterations_total"] == 79
    assert row["scf_iterations_last"] == 8
    assert row["ionic_steps"] == 7
    assert row["optgeom"] is True
    assert row["exit_status"] == 0
    assert "exit_message" not in row


def test_parse_crystal_incomplete_optimisation_reports_failure():
    row = parse_crystal_output(CRYSTAL / "optimise_incomplete_OUTPUT")

    assert row["scf_converged"] is True
    assert row["program_finished"] is False
    assert row["total_energy"] == pytest.approx(-3504.56)
    assert row["scf_iterations_total"] == 9
    assert row["scf_iterations_last"] == 3
    assert row["ionic_steps"] == 2
    assert row["exit_status"] == 1
    assert row["exit_message"] == "Geometry relaxation did not converge"


def test_parse_crystal_interrupted_after_scf():
    # The run converged the SCF and wrote the final energy, then died before
    # its elastic data: the interruption is a confirmed failure even though
    # the energy is usable
    row = parse_crystal_output(CRYSTAL / "scf_OUTPUT")

    assert row["total_energy"] == pytest.approx(-15274.03)
    assert row["scf_converged"] is True
    assert row["program_finished"] is False
    assert row["scf_iterations_total"] == 15
    assert row["scf_iterations_last"] == 15
    assert row["ionic_steps"] is None
    assert row["exit_status"] == 1
    # The missing required result is reported before the interruption itself
    assert row["exit_message"] == "No elastic constants data (ELASTIC.DAT)"


def test_parse_crystal_interrupted_scf_without_energy():
    row = parse_crystal_output(CRYSTAL / "scf_unfinished_OUTPUT")

    assert row["total_energy"] is None
    assert row["scf_converged"] is None
    assert row["program_finished"] is False
    assert row["exit_status"] == 1
    assert row["exit_message"] == "No elastic constants data (ELASTIC.DAT)"


def test_parse_crystal_freqcalc_aborted_after_energy():
    # A FREQCALC that wrote the SCF energy but was killed before the
    # frequency tables: the phonon result is missing
    row = parse_crystal_output(CRYSTAL / "freq_aborted_OUTPUT")

    assert row["total_energy"] == pytest.approx(-184932.48)
    assert row["scf_converged"] is True
    assert row["program_finished"] is False
    assert row["scf_iterations_total"] == 14
    assert row["exit_status"] == 1
    assert row["exit_message"] == "Frequency calculation produced no frequency block"


def test_parse_crystal_unreadable_output_is_reported_not_raised():
    row = parse_crystal_output(CRYSTAL / "unreadable_OUTPUT")

    assert row["exit_status"] == 1
    assert "Cell is collapsed" in row["exit_message"]
    assert row["chemical_formula"] == ""
    assert row["total_energy"] != row["total_energy"]


def test_parse_fleur_out_xml_physics_fields():
    row = parse_fleur_output(FLEUR / "out.xml")

    assert row["chemical_formula"] == "Cu2O"
    assert row["total_energy"] == pytest.approx(-184196.3759319529)
    assert row["fermi_energy"] == pytest.approx(4.453334)
    assert row["bandgap"] == pytest.approx(0.16)
    assert row["program_finished"] is True
    assert row["scf_residual"] == pytest.approx(3.4e-09)
    # No inp.xml next to the fixture: no threshold, convergence undetermined
    assert row["scf_converged"] is None
    assert row["scf_iterations_total"] == 450
    assert row["scf_iterations_last"] == 450
    assert row["space_group"] == 224
    assert row["exit_status"] is None
    assert "SCF convergence" in row["exit_message"]


def test_fleur_iteration_counters(tmp_path):
    # numberForCurrentRun of the last full iteration counts the steps of its
    # run, overallNumber continues across restart runs, and a truncated XML
    # keeps the last complete tag
    assert _iteration_counts(FLEUR / "out.xml") == (450, 450)

    text = (FLEUR / "out.xml").read_text()
    restarted = tmp_path / "restart.xml"
    restarted.write_text(
        text.replace(
            '<iteration numberForCurrentRun="  450" overallNumber="  450">',
            '<iteration numberForCurrentRun="   50" overallNumber="  500">',
        )
    )
    assert _iteration_counts(restarted) == (50, 500)

    truncated = tmp_path / "truncated.xml"
    truncated.write_text(text[: text.index("</scfLoop>")])
    assert _iteration_counts(truncated) == (450, 450)


def test_phonon_blocks_expand_degenerate_modes():
    text = """
  DISPERSION K POINT NUMBER     1 COORD:  G(  0  0  0 )    WEIGHT:    1.

    MODES         EIGV          FREQUENCIES     IRREP  IR   INTENS    RAMAN
             (HARTREE**2)   (CM**-1)     (THZ)             (KM/MOL)
    1-   1   -0.3484E-22      0.0000    0.0000  (Au )   A (     0.00)   I
    2-   3   -0.2974E-22     -5.0000   -0.1500  (E1u)   A (     0.00)   I
    4-   5    0.6082E-06    171.1565    5.1311  (E2g)   I (     0.00)   A
    6-   6    0.2523E-05    348.6116   10.4511  (Bg )   I (     0.00)   I

  DISPERSION K POINT NUMBER     2 COORD:  R(  0  1  0 )    WEIGHT:    1.

    MODES         EIGV          FREQUENCIES     IRREP
             (HARTREE**2)   (CM**-1)     (THZ)
    1-   6    0.6082E-06    171.1565    5.1311  (  1)
"""
    parsed = parse_phonon_from_output(text)

    assert parsed["phonon_modes_count"] == 6
    # 6 + 6 branches, the degenerate ranges expanded
    assert len(parsed["details"]) == 12
    assert parsed["phonon_n_imag"] == 2
    gamma = [d for d in parsed["details"] if d["q_point"] == [0.0, 0.0, 0.0]]
    assert [d["branch_index"] for d in gamma] == [1, 2, 3, 4, 5, 6]
    assert gamma[2]["frequency_thz"] == pytest.approx(-0.15)
    point_two = [d for d in parsed["details"] if d["q_point"] == [0.0, 1.0, 0.0]]
    assert len(point_two) == 6
    # statistics run over the expanded list of 12 values
    expanded = [0.0, -0.15, -0.15, 5.1311, 5.1311, 10.4511] + [5.1311] * 6
    assert parsed["phonon_freq_min"] == pytest.approx(-0.15)
    assert parsed["phonon_freq_max"] == pytest.approx(10.4511)
    assert parsed["phonon_freq_mean"] == pytest.approx(sum(expanded) / 12)


def test_parse_fleur_truncated_after_scf_keeps_energy_and_marks_failure(tmp_path):
    text = (FLEUR / "out.xml").read_text()
    truncated = tmp_path / "out.xml"
    truncated.write_text(text[: text.index("</scfLoop>")])

    row = parse_fleur_output(truncated)

    # The recovered energy stays in the row as diagnostics, the truncation is
    # a confirmed interruption
    assert row["total_energy"] == pytest.approx(-184196.3759319529)
    assert row["fermi_energy"] == pytest.approx(4.453334)
    assert row["scf_iterations_total"] == 450
    assert row["program_finished"] is False
    assert row["exit_status"] == 1
    assert (
        row["exit_message"] == "FLEUR out.xml is truncated; results may be incomplete"
    )


def test_parse_fleur_out_error(tmp_path):
    out_xml = tmp_path / "out.xml"
    shutil.copy(FLEUR / "out.xml", out_xml)

    (tmp_path / "out.error").write_text("MPI_ABORT was invoked on rank 40\n")
    row = parse_fleur_output(out_xml)
    assert row["program_finished"] is False
    assert row["exit_status"] == 1
    assert row["exit_message"] == (
        "FLEUR did not finish successfully (MPI_ABORT was invoked in out.error)"
    )

    (tmp_path / "out.error").write_text(
        "Run finished successfully\nStop message: all done\n"
    )
    row = parse_fleur_output(out_xml)
    assert row["program_finished"] is True
    assert row["exit_status"] is None


def test_parse_fleur_scf_threshold(tmp_path):
    out_xml = tmp_path / "out.xml"
    shutil.copy(FLEUR / "out.xml", out_xml)
    (tmp_path / "inp.xml").write_text(
        '<calculationParameters minDistance="0.0001000000" maxiter="450"/>'
    )

    row = parse_fleur_output(out_xml)
    assert row["scf_residual"] == pytest.approx(3.4e-09)
    assert row["scf_converged"] is True
    assert row["exit_status"] == 0

    text = (FLEUR / "out.xml").read_text()
    (tmp_path / "out.xml").write_text(text.replace("0.0000000034", "0.01"))
    row = parse_fleur_output(out_xml)
    assert row["scf_residual"] == pytest.approx(0.01)
    assert row["scf_converged"] is False
    assert row["exit_status"] == 1
    assert row["exit_message"] == (
        "Electronic SCF convergence was not reached (density residual 0.01 >= threshold 0.0001)"
    )


def test_parse_fleur_threshold_from_embedded_input(tmp_path):
    # Archives without a separate inp.xml: the threshold of the <scfLoop>
    # header inside out.xml is used
    out_xml = tmp_path / "out.xml"
    text = (FLEUR / "out.xml").read_text()
    text = text.replace(
        '<scfLoop itmax="450" minDistance="0.0000000000"',
        '<scfLoop itmax="450" minDistance="0.0001000000"',
    )
    out_xml.write_text(text.replace("0.0000000034", "0.01"))

    row = parse_fleur_output(out_xml)
    assert row["scf_converged"] is False
    assert row["exit_status"] == 1


def test_parse_fleur_missing_completion_marker(tmp_path):
    # A syntactically valid XML without the endDateAndTime completion marker
    # is an interrupted run
    out_xml = tmp_path / "out.xml"
    text = (FLEUR / "out.xml").read_text()
    marker_line = next(line for line in text.splitlines() if "<endDateAndTime" in line)
    out_xml.write_text(text.replace(marker_line, ""))

    row = parse_fleur_output(out_xml)
    assert row["program_finished"] is False
    assert row["exit_status"] == 1
    assert row["exit_message"] == (
        "FLEUR did not finish normally (no endDateAndTime completion marker)"
    )


def test_parse_fleur_unconverged_residual_without_threshold(tmp_path):
    # minDistance=0 leaves the convergence undetermined; the actual residual
    # stays in the row for the analyst
    out_xml = tmp_path / "out.xml"
    text = (FLEUR / "out.xml").read_text()
    out_xml.write_text(text.replace("0.0000000034", "0.01"))

    row = parse_fleur_output(out_xml)

    assert row["scf_residual"] == pytest.approx(0.01)
    assert row["scf_converged"] is None
    assert row["exit_status"] is None


def test_parse_crystal_forces_from_output():
    # CARTESIAN FORCES IN HARTREE/BOHR of the last SCF, one line per atom
    row = parse_crystal_output(CRYSTAL / "forces_freqcalc_OUTPUT")

    forces = row["final_forces"]
    assert len(forces) == 8
    assert forces[0][0] == pytest.approx(-2.156799846240e-10, abs=1e-16)
    assert row["force_unit"] == "Hartree/Bohr"


def test_parse_fleur_text_output_reports_missing_energy(tmp_path):
    out = tmp_path / "out"
    out.write_text("Total execution time: 3600sec\n")

    row = parse_fleur_output(out)

    assert row["program_finished"] is True
    assert row["exit_status"] == 1
    assert (
        row["exit_message"]
        == "Text FLEUR output does not contain the final energy; parse out.xml instead"
    )
    assert row["duration"] == pytest.approx(1.0)


def test_parse_fleur_text_output_with_energy(tmp_path):
    # Old text-only runs still print the final energy in Hartree
    out = tmp_path / "out"
    out.write_text(
        "---->    total energy=   -100.5000000000 htr\n"
        "FERHIS:  Fermi-Energy by histogram:\n"
        "          bandgap                     :   0.031891 htr\n"
        "Total execution time: 844sec\n"
    )

    row = parse_fleur_output(out)

    assert row["total_energy"] == pytest.approx(-100.5 * 27.2114, abs=0.011)
    assert row["bandgap"] == pytest.approx(0.031891 * 27.2114, abs=0.011)
    assert row["program_finished"] is True
    assert row["exit_status"] is None
    assert "SCF convergence" in row["exit_message"]


def test_report_keeps_phonons_of_a_plain_output(tmp_path):
    # A FREQCALC writes its MODES blocks into the OUTPUT itself; the phonons
    # must be parsed from it even without any side DAT file
    data = tmp_path / "freqcalc"
    data.mkdir()
    shutil.copy(CRYSTAL / "forces_freqcalc_OUTPUT", data / "OUTPUT")
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli, ["--path", str(tmp_path), "--output-dir", str(output)]
    )
    assert result.exit_code == 0, (result.output, result.exception)

    rows = read_json_rows(output)
    row = next(r for r in rows if r["engine"] == "crystal")
    assert row["has_phonons"] is True
    assert row["phonon_modes_count"] == 6
    assert row["exit_status"] == 0
    # 4 k-points x 6 branches of the Ti fixture
    csv_files = list(output.glob("phonon_summary_*.csv"))
    assert csv_files
    assert csv_files[0].read_text().count("\n") == 25


def test_report_reads_a_single_calculation_folder(tmp_path):
    data = tmp_path / "single"
    data.mkdir()
    shutil.copy(CRYSTAL / "optimise_converged_OUTPUT", data / "OUTPUT")
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli, ["--path", str(data), "--output-dir", str(output)]
    )
    assert result.exit_code == 0, (result.output, result.exception)

    rows = read_json_rows(output)
    assert len(rows) == 1
    assert rows[0]["exit_status"] == 0
    assert next(output.glob("summary_*.csv")).read_text().count("\n") == 2


def test_report_keeps_both_stages_of_a_directory(tmp_path):
    data = tmp_path / "combined"
    data.mkdir()
    shutil.copy(CRYSTAL / "combined_scf_OUTPUT", data / "OUTPUT")
    shutil.copy(CRYSTAL / "combined_prop_OUTPUT_prop", data / "OUTPUT_prop")
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli, ["--path", str(data), "--output-dir", str(output)]
    )
    assert result.exit_code == 0, (result.output, result.exception)

    rows = read_json_rows(output)
    by_name = {Path(row["output_path"]).name: row for row in rows}
    assert set(by_name) == {"OUTPUT", "OUTPUT_prop"}

    scf = by_name["OUTPUT"]
    assert scf["calc_type"] == "scf"
    # the SCF row keeps its energy; the side files of the properties stage
    # do not duplicate frequencies onto it
    assert scf["total_energy"] == pytest.approx(-7380.22)
    assert scf["exit_status"] == 0
    assert not scf.get("has_phonons")

    prop = by_name["OUTPUT_prop"]
    assert prop["calc_type"] == "properties"
    assert prop["exit_status"] is None
    assert prop["exit_message"] == "Could not determine: requested result"


def build_tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    data = tmp_path / "calculations"
    converged = data / "converged"
    incomplete = data / "incomplete"
    fleur_dir = data / "fleur_run"
    for target in (converged, incomplete, fleur_dir):
        target.mkdir(parents=True)
    shutil.copy(CRYSTAL / "optimise_converged_OUTPUT", converged / "OUTPUT")
    shutil.copy(CRYSTAL / "optimise_incomplete_OUTPUT", incomplete / "OUTPUT")
    shutil.copy(FLEUR / "out.xml", fleur_dir / "out.xml")
    return converged, incomplete, fleur_dir


def read_json_rows(output: Path) -> list[dict]:
    return json.loads(next(output.glob("summary_*.json")).read_text())


def test_report_keeps_failed_rows_out_of_csv_and_lists_them(tmp_path):
    converged, incomplete, fleur_dir = build_tree(tmp_path)
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli,
        ["--path", str(tmp_path / "calculations"), "--output-dir", str(output)],
    )
    assert result.exit_code == 0, (result.output, result.exception)

    rows = read_json_rows(output)
    by_path = {row["output_path"]: row for row in rows}
    assert by_path[str(converged / "OUTPUT")]["exit_status"] == 0
    failed = by_path[str(incomplete / "OUTPUT")]
    assert failed["exit_status"] == 1
    assert failed["exit_message"] == "Geometry relaxation did not converge"
    assert by_path[str(fleur_dir / "out.xml")]["exit_status"] is None

    csv_text = next(output.glob("summary_*.csv")).read_text()
    assert str(incomplete / "OUTPUT") not in csv_text
    assert str(converged / "OUTPUT") in csv_text
    assert str(fleur_dir / "out.xml") in csv_text

    report = next(output.glob("report_crystal_*.txt")).read_text()
    assert "Geometry relaxation did not converge" in report
    assert str(incomplete / "OUTPUT") in report


def test_skip_errors_clears_the_csv_but_keeps_the_diagnostics(tmp_path):
    converged, incomplete, fleur_dir = build_tree(tmp_path)
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli,
        [
            "--path",
            str(tmp_path / "calculations"),
            "--output-dir",
            str(output),
            "--skip-errors",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)

    # The JSON and the error reports keep every row and its reason
    rows = read_json_rows(output)
    paths = {row["output_path"] for row in rows}
    assert str(incomplete / "OUTPUT") in paths
    assert str(converged / "OUTPUT") in paths

    csv_text = next(output.glob("summary_*.csv")).read_text()
    assert str(incomplete / "OUTPUT") not in csv_text
    assert str(fleur_dir / "out.xml") not in csv_text
    assert str(converged / "OUTPUT") in csv_text

    report = next(output.glob("report_crystal_*.txt")).read_text()
    assert "Geometry relaxation did not converge" in report
    assert str(incomplete / "OUTPUT") in report


def test_skip_errors_drops_rows_with_unknown_status(tmp_path):
    # A properties row with an undetermined result is not a confirmed success
    data = tmp_path / "calculations"
    prop = data / "prop"
    prop.mkdir(parents=True)
    shutil.copy(CRYSTAL / "combined_prop_OUTPUT_prop", prop / "OUTPUT_prop")
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli,
        ["--path", str(data), "--output-dir", str(output), "--skip-errors"],
    )
    assert result.exit_code == 0, (result.output, result.exception)

    rows = read_json_rows(output)
    assert rows and rows[0]["exit_status"] is None
    csv_files = list(output.glob("summary_*.csv"))
    assert not csv_files


def test_require_scf_convergence_keeps_only_confirmed_rows(tmp_path):
    from dft_organizer.reporting import save_reports

    rows = [
        {"engine": "crystal", "calc_type": "scf", "exit_status": 0, "scf_converged": True,
         "chemical_formula": "Si", "output_path": "crystal_confirmed"},
        {"engine": "crystal", "calc_type": "scf", "exit_status": 0, "scf_converged": None,
         "chemical_formula": "Si", "output_path": "crystal_unknown"},
        {"engine": "fleur", "calc_type": "optimise", "exit_status": 0, "scf_converged": None,
         "chemical_formula": "Cu2O", "output_path": "fleur_unknown"},
        {"engine": "abacus", "calc_type": "scf", "exit_status": 0, "scf_converged": False,
         "chemical_formula": "Si", "output_path": "abacus_unconverged"},
        {"engine": "abacus", "calc_type": "scf", "exit_status": 0, "scf_converged": True,
         "chemical_formula": "Si", "output_path": "abacus_confirmed"},
        {"source": "phonopy", "calc_type": "phonon", "exit_status": 0, "has_phonons": False,
         "chemical_formula": "Si", "output_path": "phonopy_row"},
        {"engine": "crystal", "calc_type": "phonon", "exit_status": 0, "scf_converged": None,
         "chemical_formula": "Si", "output_path": "crystal_frequencies"},
    ]

    save_reports(tmp_path, rows, {}, {}, output_dir=tmp_path / "plain")
    with next((tmp_path / "plain").glob("summary_*.csv")).open() as stream:
        paths = {row["output_path"] for row in csv.DictReader(stream)}
    assert paths == {row["output_path"] for row in rows}

    save_reports(tmp_path, rows, {}, {}, output_dir=tmp_path / "strict_scf", require_scf_conv=True)
    with next((tmp_path / "strict_scf").glob("summary_*.csv")).open() as stream:
        paths = {row["output_path"] for row in csv.DictReader(stream)}
    assert paths == {"crystal_confirmed", "abacus_confirmed", "phonopy_row", "crystal_frequencies"}
    # the JSON keeps every row for diagnosis
    assert len(read_json_rows(tmp_path / "strict_scf")) == len(rows)


def test_require_scf_convergence_drops_unconfirmed_fleur_rows(tmp_path):
    # The FLEUR row of the PR review: a normal completion with no readable
    # SCF threshold. It remains visible by default but cannot identify phonons.
    data = tmp_path / "calculations"
    fleur_dir = data / "group_a" / "fleur_run"
    phonopy_dir = data / "group_a" / "PhonopyCalculation"
    crystal_dir = data / "group_b" / "crystal"
    abacus_dir = data / "group_b" / "abacus"
    for directory in (fleur_dir, phonopy_dir, crystal_dir, abacus_dir):
        directory.mkdir(parents=True)
    shutil.copy(FLEUR / "out.xml", fleur_dir / "out.xml")
    shutil.copy(DATA / "abacus" / "relax_v310" / "running_cell-relax.log", abacus_dir / "running_cell-relax.log")
    shutil.copy(DATA / "abacus" / "relax_v310" / "STRU_ION_D", abacus_dir / "STRU_ION_D")
    shutil.copy(CRYSTAL / "optimise_converged_OUTPUT", crystal_dir / "OUTPUT")
    cell = fleur_cell(tmp_path)
    reciprocal = np.linalg.inv(cell).T
    (phonopy_dir / "qpoints.yaml").write_text(yaml.safe_dump({
        "nqpoint": 1,
        "natom": 6,
        "reciprocal_lattice": reciprocal.tolist(),
        "phonon": [{"q-position": [0, 0, 0], "band": [{"#": i, "frequency": 5.0} for i in range(1, 19)]}],
    }))
    output = tmp_path / "reports"

    result = CliRunner().invoke(cli, ["--path", str(data), "--output-dir", str(output)])
    assert result.exit_code == 0, (result.output, result.exception)
    rows = read_json_rows(output)
    fleur_row = next(row for row in rows if row["engine"] == "fleur")
    assert fleur_row["scf_converged"] is None
    assert fleur_row["exit_status"] is None
    csv_text = next(output.glob("summary_*.csv")).read_text()
    assert str(fleur_dir / "out.xml") in csv_text

    output = tmp_path / "reports_scf"
    result = CliRunner().invoke(
        cli, ["--path", str(data), "--require-scf-convergence", "--output-dir", str(output)]
    )
    assert result.exit_code == 0, (result.output, result.exception)

    with next(output.glob("summary_*.csv")).open() as stream:
        summary_paths = {row["output_path"] for row in csv.DictReader(stream)}
    assert str(fleur_dir / "out.xml") not in summary_paths
    assert str(crystal_dir / "OUTPUT") in summary_paths
    assert str(abacus_dir / "running_cell-relax.log") in summary_paths
    assert str(phonopy_dir / "qpoints.yaml") not in summary_paths
    assert not list(output.glob("phonon_summary_*.csv"))
    phonon = next(row for row in rows if row.get("source") == "phonopy")
    assert phonon["linked_output_path"] is None
    # the dropped FLEUR row stays visible in the JSON
    assert str(fleur_dir / "out.xml") in {row["output_path"] for row in read_json_rows(output)}


def fleur_cell(tmp_path: Path) -> np.ndarray:
    from ase.io import read

    atoms = read(FLEUR / "out.xml", format="fleur-outxml")
    return atoms.cell.array


def test_calc_type_filter_works_for_fleur(tmp_path):
    # The fleur branch must filter on summary["calc_type"]: the local
    # variable belongs to the crystal branch
    data = tmp_path / "calculations"
    fleur_dir = data / "fleur_run"
    fleur_dir.mkdir(parents=True)
    shutil.copy(FLEUR / "out.xml", fleur_dir / "out.xml")
    result = CliRunner().invoke(
        cli,
        ["--path", str(data), "--engine", "fleur", "--calc-type", "scf", "--output-dir", str(tmp_path / "r1")],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    rows = read_json_rows(tmp_path / "r1")
    assert [row["calc_type"] for row in rows] == ["scf"]

    result = CliRunner().invoke(
        cli,
        ["--path", str(data), "--engine", "fleur", "--calc-type", "phonon", "--output-dir", str(tmp_path / "r2")],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    # no rows survive the phonon filter: no summary is written
    assert not list((tmp_path / "r2").glob("summary_*.json"))


def test_calc_type_filter_works_in_a_mixed_tree(tmp_path):
    # The result must not depend on the walk order across engines
    data = tmp_path / "calculations"
    crystal_dir = data / "z_crystal"
    fleur_dir = data / "a_fleur"
    for target in (crystal_dir, fleur_dir):
        target.mkdir(parents=True)
    shutil.copy(CRYSTAL / "optimise_converged_OUTPUT", crystal_dir / "OUTPUT")
    shutil.copy(FLEUR / "out.xml", fleur_dir / "out.xml")
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli,
        ["--path", str(data), "--engine", "fleur", "--calc-type", "scf", "--output-dir", str(output)],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    rows = read_json_rows(output)
    assert rows and all(row["engine"] == "fleur" and row["calc_type"] == "scf" for row in rows)


def test_phonon_table_follows_the_date_filter(tmp_path):
    data = tmp_path / "calculations"
    freqcalc = data / "freqcalc"
    freqcalc.mkdir(parents=True)
    shutil.copy(CRYSTAL / "forces_freqcalc_OUTPUT", freqcalc / "OUTPUT")
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli,
        ["--path", str(data), "--from-date", "2026-01-01", "--output-dir", str(output)],
    )
    assert result.exit_code == 0, (result.output, result.exception)

    rows = read_json_rows(output)
    assert rows and rows[0]["has_phonons"] is True
    csv_files = list(output.glob("phonon_summary_*.csv"))
    assert csv_files and csv_files[0].read_text().count("\n") == 25


def test_skip_errors_drops_the_frequencies_of_failed_rows(tmp_path):
    # A FREQCALC truncated after its first MODES block: the row reports a
    # failure and carries 6 frequencies - both leave the report together
    data = tmp_path / "calculations"
    freqcalc = data / "partial_freqcalc"
    freqcalc.mkdir(parents=True)
    text = (CRYSTAL / "forces_freqcalc_OUTPUT").read_text()
    headers = list(re.finditer(r"MODES\s+EIGV\s+FREQUENCIES", text))
    assert len(headers) >= 2
    (freqcalc / "OUTPUT").write_text(text[: headers[1].start()])

    # The default run keeps the failed row and its 6 frequencies
    default_output = tmp_path / "default"
    result = CliRunner().invoke(
        cli, ["--path", str(data), "--output-dir", str(default_output)]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    rows = read_json_rows(default_output)
    assert rows[0]["exit_status"] == 1
    assert rows[0]["has_phonons"] is True

    # With --skip-errors the row and its frequencies leave together
    output = tmp_path / "reports"
    result = CliRunner().invoke(
        cli,
        ["--path", str(data), "--skip-errors", "--output-dir", str(output)],
    )
    assert result.exit_code == 0, (result.output, result.exception)

    assert read_json_rows(output)  # the JSON keeps the failed row
    csv_files = list(output.glob("summary_*.csv"))
    assert not csv_files  # nothing survived the CSV filters
    assert not list(output.glob("phonon_summary_*.csv"))


def test_empty_freq_dat_is_not_a_result(tmp_path):
    data = tmp_path / "calculations"
    freqcalc = data / "freqcalc"
    freqcalc.mkdir(parents=True)
    shutil.copy(CRYSTAL / "scf_OUTPUT", freqcalc / "OUTPUT")
    (freqcalc / "FREQ.DAT").write_text("")
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli, ["--path", str(data), "--output-dir", str(output)]
    )
    assert result.exit_code == 0, (result.output, result.exception)

    rows = read_json_rows(output)
    row = next(r for r in rows if r["engine"] == "crystal")
    assert row["calc_type"] == "phonon"
    assert row["exit_status"] == 1
    assert row["exit_message"] == "Frequency calculation produced no frequency block"
    assert row["has_phonons"] is False


def test_empty_phonon_dat_falls_back_to_usable_freq_dat(tmp_path):
    data = tmp_path / "calculations"
    data.mkdir()
    shutil.copy(CRYSTAL / "combined_scf_OUTPUT", data / "OUTPUT")
    (data / "PHONON.DAT").touch()
    freq_file = data / "FREQ.DAT"
    freq_file.write_text("100 200 300 400 500 600\n")
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli, ["--path", str(data), "--skip-errors", "--output-dir", str(output)]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    row, = read_json_rows(output)
    assert row["exit_status"] == 0
    assert row["has_phonons"] is True
    with next(output.glob("phonon_summary_*.csv")).open() as stream:
        frequencies = list(csv.DictReader(stream))
    assert len(frequencies) == 6
    assert {record["source_file"] for record in frequencies} == {str(freq_file)}


@pytest.mark.parametrize(
    "filters",
    [("--skip-errors",), ("--from-date", "2000-01-01")],
)
def test_phonon_filters_distinguish_stages_with_one_uuid(tmp_path, filters):
    data = tmp_path / "calculations"
    stage = data / "12" / "34" / "5678-1234-1234-1234-123456789abc"
    stage.mkdir(parents=True)
    text = (CRYSTAL / "forces_freqcalc_OUTPUT").read_text()
    cutoff = text.index("NORMAL MODES NORMALIZED TO CLASSICAL AMPLITUDES")
    output_file = stage / "OUTPUT"
    output_file.write_text(text[:cutoff])
    os.utime(output_file, (904000000, 904000000))
    prop = stage / "OUTPUT_prop"
    shutil.copy(CRYSTAL / "combined_prop_OUTPUT_prop", prop)
    (stage / "FREQ.DAT").write_text("100 200 300 400 500 600\n")
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli, ["--path", str(data), "--output-dir", str(output), *filters]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    with next(output.glob("summary_*.csv")).open() as stream:
        assert [row["output_path"] for row in csv.DictReader(stream)] == [str(prop)]
    with next(output.glob("phonon_summary_*.csv")).open() as stream:
        assert [row["output_path"] for row in csv.DictReader(stream)] == [str(prop)] * 6


def test_out_error_order_decides(tmp_path):
    out_xml = tmp_path / "out.xml"
    shutil.copy(FLEUR / "out.xml", out_xml)

    (tmp_path / "out.error").write_text("Run finished successfully\nMPI_ABORT was invoked on rank 40\n")
    row = parse_fleur_output(out_xml)
    assert row["exit_status"] == 1
    assert row["program_finished"] is False

    (tmp_path / "out.error").write_text("MPI_ABORT was invoked on rank 40\nRun finished successfully\n")
    row = parse_fleur_output(out_xml)
    assert row["exit_status"] is None
    assert row["program_finished"] is True


def test_text_output_respects_out_error(tmp_path):
    out = tmp_path / "out"
    out.write_text(
        "---->    total energy=   -100.5000000000 htr\n"
        "Total execution time: 844sec\n"
    )
    (tmp_path / "out.error").write_text("MPI_ABORT was invoked on rank 40\n")

    row = parse_fleur_output(out)
    assert row["program_finished"] is False
    assert row["exit_status"] == 1
    assert "MPI_ABORT was invoked" in row["exit_message"]


@pytest.mark.parametrize("engine", ["abacus", "fleur", "crystal"])
@pytest.mark.parametrize("mixed", [False, True])
def test_qpoints_are_attributed_before_the_engine_filter(tmp_path, engine, mixed):
    data = tmp_path / "calculations"
    fleur_dir = data / "fleur_run"
    phonopy_dir = data / "PhonopyCalculation"
    fleur_dir.mkdir(parents=True)
    phonopy_dir.mkdir(parents=True)
    shutil.copy(FLEUR / "out.xml", fleur_dir / "out.xml")
    (fleur_dir / "inp.xml").write_text('<scfLoop minDistance="0.0001"/>')
    cell = fleur_cell(tmp_path)
    if mixed:
        abacus_dir = data / "abacus_run"
        abacus_dir.mkdir()
        relax = DATA / "abacus" / "relax_v310"
        structure_file = relax / "STRU_ION_D"
        atoms = read_structure(structure_file)
        scale = (abs(np.linalg.det(cell)) / atoms.get_volume()) ** (1 / 3)
        structure = structure_file.read_text().replace("1.8897261255", str(1.8897261255 * scale))
        (abacus_dir / structure_file.name).write_text(structure)
        shutil.copy(relax / "running_cell-relax.log", abacus_dir)
    reciprocal = np.linalg.inv(cell).T
    (phonopy_dir / "qpoints.yaml").write_text(yaml.safe_dump({
        "nqpoint": 1,
        "natom": 6,
        "reciprocal_lattice": reciprocal.tolist(),
        "phonon": [{"q-position": [0, 0, 0], "band": [{"#": i, "frequency": 5.0} for i in range(1, 19)]}],
    }))
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli,
        ["--path", str(data), "--engine", engine, "--calc-type", "phonon", "--output-dir", str(output)],
    )
    assert result.exit_code == 0, (result.output, result.exception)

    if mixed:
        phonon, = read_json_rows(output)
        assert phonon["engine"] is None
        assert "different engines" in phonon["exit_message"]
        assert not list(output.glob("phonon_summary_*.csv"))
    elif engine == "fleur":
        phonon, = read_json_rows(output)
        assert phonon["engine"] == "fleur"
        assert phonon["chemical_formula"] == "Cu2O"
        assert phonon["optimise_link_confirmed"] is False
        assert phonon["geometry_matched"] is True
        assert list(output.glob("phonon_summary_*.csv"))
    else:
        assert not list(output.glob("summary_*.json"))
        assert not list(output.glob("phonon_summary_*.csv"))


def test_report_lists_broken_fleur_xml_as_failed(tmp_path):
    data = tmp_path / "calculations"
    fleur_dir = data / "broken_run"
    fleur_dir.mkdir(parents=True)
    shutil.copy(FLEUR / "broken_out.xml", fleur_dir / "out.xml")
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli,
        ["--path", str(data), "--output-dir", str(output)],
    )
    assert result.exit_code == 0, (result.output, result.exception)

    rows = read_json_rows(output)
    row = next(r for r in rows if r["engine"] == "fleur")
    assert row["exit_status"] == 1
    assert (
        row["exit_message"] == "FLEUR out.xml is truncated; results may be incomplete"
    )

    report = next(output.glob("report_fleur_*.txt")).read_text()
    assert str(fleur_dir / "out.xml") in report
    csv_files = list(output.glob("summary_*.csv"))
    assert not csv_files or str(fleur_dir / "out.xml") not in csv_files[0].read_text()


def test_dft_pack_respects_skip_errors_and_writes_phonons(tmp_path):
    from dft_organizer.archive import archive_and_save

    data = tmp_path / "calculations"
    good = data / "freqcalc"
    failed = data / "partial_freqcalc"
    for directory in (good, failed):
        directory.mkdir(parents=True)
    shutil.copy(CRYSTAL / "forces_freqcalc_OUTPUT", good / "OUTPUT")
    text = (CRYSTAL / "forces_freqcalc_OUTPUT").read_text()
    headers = list(re.finditer(r"MODES\s+EIGV\s+FREQUENCIES", text))
    (failed / "OUTPUT").write_text(text[: headers[1].start()])

    archive_and_save(data, skip_errors=True)

    # dft-pack honors --skip-errors: the failed FREQCALC leaves the CSV
    # together with its six frequencies, the JSON keeps both rows
    with next(tmp_path.glob("summary_*.csv")).open() as stream:
        paths = {row["output_path"] for row in csv.DictReader(stream)}
    assert str(good / "OUTPUT") in paths
    assert str(failed / "OUTPUT") not in paths
    with next(tmp_path.glob("phonon_summary_*.csv")).open() as stream:
        phonon_paths = {row["output_path"] for row in csv.DictReader(stream)}
    assert phonon_paths == {str(good / "OUTPUT")}
    assert str(failed / "OUTPUT") in {row["output_path"] for row in read_json_rows(tmp_path)}


def test_summary_json_holds_null_instead_of_nan(tmp_path):
    # The placeholder row of a broken out.xml carries non-finite floats;
    # the JSON must hold null so strict parsers accept the file
    data = tmp_path / "calculations"
    fleur_dir = data / "broken_run"
    fleur_dir.mkdir(parents=True)
    shutil.copy(FLEUR / "broken_out.xml", fleur_dir / "out.xml")
    output = tmp_path / "reports"

    result = CliRunner().invoke(cli, ["--path", str(data), "--output-dir", str(output)])
    assert result.exit_code == 0, (result.output, result.exception)

    json_path = next(output.glob("summary_*.json"))
    text = json_path.read_text()
    assert "NaN" not in text and "Infinity" not in text
    rows = json.loads(text)
    json.dumps(rows, allow_nan=False)
    placeholder = next(row for row in rows if row["engine"] == "fleur")
    assert placeholder["duration"] is None
    assert placeholder["bandgap"] is None
    assert placeholder["sum_sq_disp"] is None


def test_unparseable_fleur_xml_has_no_formula(tmp_path):
    out_xml = tmp_path / "out.xml"
    out_xml.write_text("this is not xml at all\n")

    row = parse_fleur_output(out_xml)
    assert row["exit_status"] == 1
    assert "could not be parsed" in row["exit_message"]
    assert row["chemical_formula"] is None


def test_crystal_status_and_export_share_one_parse(tmp_path, monkeypatch):
    from dft_organizer import reporting
    from dft_organizer.crystal_parser import summary

    shutil.copy(CRYSTAL / "combined_scf_OUTPUT", tmp_path / "OUTPUT")
    (tmp_path / "FREQ.DAT").write_text("100 200 300 400 500 600\n")
    calls = []
    parse = summary.parse_crystal_phonons

    def counted(path, **kwargs):
        calls.append(path)
        return parse(path, **kwargs)

    monkeypatch.setattr(summary, "parse_crystal_phonons", counted)
    monkeypatch.setattr(reporting, "parse_crystal_phonons", counted)
    rows, _, _, details = reporting.scan_calculations(tmp_path, verbose=False)
    assert rows[0]["exit_status"] == 0
    assert len(details) == 6
    assert calls == [tmp_path / "OUTPUT"]


def test_missing_final_density_cannot_confirm_fleur_scf(tmp_path):
    xml = tmp_path / "out.xml"
    text = (FLEUR / "out.xml").read_text()
    xml.write_text(re.sub(r"<densityConvergence.*?</densityConvergence>", "", text, flags=re.S))
    (tmp_path / "inp.xml").write_text('<scfLoop minDistance="0.0001"/>')
    row = parse_fleur_output(xml)
    assert row["scf_converged"] is None
    assert row["exit_status"] is None
