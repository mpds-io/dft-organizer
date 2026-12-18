import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("aiida_abacus")
from click.testing import CliRunner

from dft_organizer.cli.report_cli import cli

DATA = Path(__file__).parent / "fixtures" / "abacus"
SCF = "ABACUS v3.11.0\n SELF-CONSISTENT\n"
FAILED_RELAXATION = (
    "ABACUS v3.11.0\n"
    " --> #ION MOVE# 1  #ELEC ITER# 5\n"
    " E_gap(k) 0.1 1.5\n"
    " #SCF IS CONVERGED#\n"
    " Relaxation is not converged after reaching relax_nmax!\n"
    " !FINAL_ETOT_IS -1.0 eV\n"
)


def copy_fixture(source: str, target: Path, names=("running_scf.log", "STRU")) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy(DATA / source / name, target / name)


def run_report(data: Path, output: Path, *options: str):
    result = CliRunner().invoke(
        cli, ["--path", str(data), "--engine", "abacus", "--output-dir", str(output), *options]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    rows = json.loads(next(output.glob("summary_*.json")).read_text())
    return {row["output_path"]: row for row in rows}


def test_abacus_report_reads_real_logs_in_both_layouts(tmp_path):
    data = tmp_path / "calculations"
    copy_fixture("scf", data / "scf")
    copy_fixture("scf", data / "scf" / "OUT.aiida")
    copy_fixture("relax_v310", data / "relax" / "OUT.aiida", ("running_cell-relax.log", "STRU_ION_D"))
    output = tmp_path / "reports"

    rows = run_report(data, output)

    scf = rows[str(data / "scf" / "running_scf.log")]
    assert scf["calc_type"] == "scf"
    assert scf["chemical_formula"] == "Si"
    assert scf["composition_n_atoms"] == "Si|2"
    assert scf["total_energy"] == pytest.approx(-229.6543583197)
    assert scf["fermi_energy"] == pytest.approx(6.6855485577)
    assert scf["bandgap"] == pytest.approx(0.6368515574)
    assert scf["scf_iterations_total"] == 6
    assert scf["ionic_steps"] == 1
    assert scf["scf_iterations_last"] == 6
    assert scf["scf_converged"] is True
    assert scf["duration"] == pytest.approx(3 / 3600)
    assert scf["force_unit"] == "eV/Angstrom"
    assert len(scf["final_forces"]) == 2
    assert scf["exit_status"] == 0

    relax = rows[str(data / "relax" / "OUT.aiida" / "running_cell-relax.log")]
    assert relax["calc_type"] == "optimise"
    assert relax["chemical_formula"] == "Si"
    assert relax["fermi_energy"] == pytest.approx(6.34394922818)
    assert relax["scf_iterations_total"] == 11
    assert relax["ionic_steps"] == 3
    assert relax["scf_iterations_last"] == 3
    assert relax["relaxation_converged"] is True
    assert relax["stress_unit"] == "KBAR"
    assert len(relax["final_forces"]) == 2

    # The log stored twice, flat and in OUT.*, counts as one calculation
    assert len(rows) == 2
    assert next(output.glob("summary_*.csv")).read_text().count("\n") == 3


def test_abacus_report_names_every_dropped_calculation(tmp_path):
    data = tmp_path / "calculations"
    copy_fixture("scf", data / "input_name", ("STRU",))
    shutil.move(data / "input_name" / "STRU", data / "input_name" / "Si.stru")
    shutil.copy(DATA / "scf" / "running_scf.log", data / "input_name" / "running_scf.log")
    (data / "input_name" / "INPUT").write_text("suffix aiida\nstru_file Si.stru\n")
    copy_fixture("scf", data / "no_structure", ("running_scf.log",))
    (data / "broken" / "STRU").parent.mkdir(parents=True)
    (data / "broken" / "STRU").write_text("ATOMIC_POSITIONS\n")
    shutil.copy(DATA / "scf" / "running_scf.log", data / "broken" / "running_scf.log")
    (data / "unfinished" / "scf").mkdir(parents=True)
    (data / "unfinished" / "scf" / "running_scf.log").write_text(SCF)
    (data / "unfinished" / "relax").mkdir()
    (data / "unfinished" / "relax" / "running_relax.log").write_text(FAILED_RELAXATION)
    output = tmp_path / "reports"

    rows = run_report(data, output)

    named = rows[str(data / "input_name" / "running_scf.log")]
    assert named["chemical_formula"] == "Si"
    assert named["exit_status"] == 0
    assert "structure_error" in rows[str(data / "no_structure" / "running_scf.log")]
    assert "structure_error" in rows[str(data / "broken" / "running_scf.log")]
    unfinished = rows[str(data / "unfinished" / "scf" / "running_scf.log")]
    assert unfinished["exit_status"] == 1
    assert unfinished["exit_message"] == "Calculation did not finish: no final energy"
    failed = rows[str(data / "unfinished" / "relax" / "running_relax.log")]
    assert failed["bandgap"] == pytest.approx(1.5)
    assert failed["relaxation_converged"] is False
    assert failed["exit_message"] == "Geometry relaxation did not converge"

    report = next(output.glob("report_abacus_*.txt")).read_text()
    assert report.count("\n") == 4
    assert str(data / "no_structure" / "running_scf.log") in report
    assert next(output.glob("summary_*.csv")).read_text().count("\n") == 2


def test_abacus_report_finds_the_structure_of_a_flat_log(tmp_path):
    data = tmp_path / "calculations"
    calc = data / "calc"
    nested = calc / "OUT.aiida"
    nested.mkdir(parents=True)
    for name in ("running_scf.log", "STRU_FINAL"):
        shutil.copy(DATA / "scf" / {"running_scf.log": "running_scf.log", "STRU_FINAL": "STRU"}[name], nested / name)
    shutil.copy(DATA / "scf" / "running_scf.log", calc / "running_scf.log")
    output = tmp_path / "reports"

    rows = run_report(data, output)

    assert len(rows) == 1
    row = rows[str(calc / "running_scf.log")]
    assert row["chemical_formula"] == "Si"
    assert row["exit_status"] == 0
    assert next(output.glob("summary_*.csv")).read_text().count("\n") == 2
