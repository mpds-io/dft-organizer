import json
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from dft_organizer.cli.report_cli import cli
from dft_organizer.crystal_parser.summary import parse_crystal_output
from dft_organizer.fleur_parser.summary import parse_fleur_output

DATA = Path(__file__).parent / "fixtures"
CRYSTAL = DATA / "crystal"
FLEUR = DATA / "fleur"


def test_parse_crystal_converged_optimisation():
    row = parse_crystal_output(CRYSTAL / "optimise_converged_OUTPUT")

    assert row["chemical_formula"] == "Pr"
    assert row["total_energy"] == pytest.approx(-14068.5)
    assert row["fermi_energy"] == pytest.approx(1.82)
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
    assert row["total_energy"] == pytest.approx(-3504.56)
    assert row["scf_iterations_total"] == 9
    assert row["scf_iterations_last"] == 3
    assert row["ionic_steps"] == 2
    assert row["exit_status"] == 1
    assert row["exit_message"] == "Geometry relaxation did not converge"


def test_parse_crystal_scf_has_no_ionic_steps():
    row = parse_crystal_output(CRYSTAL / "scf_OUTPUT")

    assert row["total_energy"] == pytest.approx(-15274.03)
    assert row["scf_converged"] is True
    assert row["scf_iterations_total"] == 15
    assert row["scf_iterations_last"] == 15
    assert row["ionic_steps"] is None
    assert row["exit_status"] == 0


def test_parse_crystal_interrupted_scf():
    row = parse_crystal_output(CRYSTAL / "scf_unfinished_OUTPUT")

    assert row["total_energy"] is None
    assert row["scf_converged"] is None
    assert row["exit_status"] == 1
    assert row["exit_message"] == "Calculation did not finish: no final energy"


def test_parse_crystal_unreadable_output_is_reported_not_raised():
    row = parse_crystal_output(CRYSTAL / "unreadable_OUTPUT")

    assert row["exit_status"] == 1
    assert "Cell is collapsed" in row["exit_message"]
    assert row["chemical_formula"] == ""
    assert row["total_energy"] != row["total_energy"]


def test_parse_fleur_out_xml_physics_fields():
    row = parse_fleur_output(FLEUR / "out.xml")

    assert row["chemical_formula"] == "Cu2O"
    assert row["total_energy"] == pytest.approx(-184196.38)
    assert row["fermi_energy"] == pytest.approx(4.45)
    assert row["bandgap"] == pytest.approx(0.16)
    assert row["scf_iterations_total"] == 450
    assert row["scf_iterations_last"] == 1
    assert row["scf_converged"] is True
    assert row["exit_status"] == 0
    assert "exit_message" not in row


def test_parse_fleur_text_output_reports_missing_energy(tmp_path):
    out = tmp_path / "out"
    out.write_text("Total execution time: 3600sec\n")

    row = parse_fleur_output(out)

    assert row["exit_status"] == 1
    assert (
        row["exit_message"]
        == "Text FLEUR output does not contain the final energy; parse out.xml instead"
    )
    assert row["duration"] == pytest.approx(1.0)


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


def test_report_keeps_failed_rows_out_of_csv_and_lists_them(tmp_path):
    converged, incomplete, fleur_dir = build_tree(tmp_path)
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli,
        ["--path", str(tmp_path / "calculations"), "--output-dir", str(output)],
    )
    assert result.exit_code == 0, (result.output, result.exception)

    rows = json.loads(next(output.glob("summary_*.json")).read_text())
    by_path = {row["output_path"]: row for row in rows}
    assert by_path[str(converged / "OUTPUT")]["exit_status"] == 0
    failed = by_path[str(incomplete / "OUTPUT")]
    assert failed["exit_status"] == 1
    assert failed["exit_message"] == "Geometry relaxation did not converge"
    assert by_path[str(fleur_dir / "out.xml")]["exit_status"] == 0

    csv_text = next(output.glob("summary_*.csv")).read_text()
    assert str(incomplete / "OUTPUT") not in csv_text
    assert str(converged / "OUTPUT") in csv_text
    assert str(fleur_dir / "out.xml") in csv_text

    report = next(output.glob("report_crystal_*.txt")).read_text()
    assert "Geometry relaxation did not converge" in report
    assert str(incomplete / "OUTPUT") in report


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

    rows = json.loads(next(output.glob("summary_*.json")).read_text())
    row = next(r for r in rows if r["engine"] == "fleur")
    assert row["exit_status"] == 1
    assert row["exit_message"] == "Calculation did not finish: no final energy"

    report = next(output.glob("report_fleur_*.txt")).read_text()
    assert str(fleur_dir / "out.xml") in report
    csv_files = list(output.glob("summary_*.csv"))
    assert not csv_files or str(fleur_dir / "out.xml") not in csv_files[0].read_text()


def test_skip_errors_drops_failed_calculations(tmp_path):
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

    rows = json.loads(next(output.glob("summary_*.json")).read_text())
    paths = {row["output_path"] for row in rows}
    assert str(incomplete / "OUTPUT") not in paths
    assert str(converged / "OUTPUT") in paths
    assert str(fleur_dir / "out.xml") in paths
