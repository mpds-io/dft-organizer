import io
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("aiida_abacus")

from dft_organizer.abacus_parser import read_structure
from dft_organizer.aiida.reporting import enrich_abacus_summary

FIXTURES = Path(__file__).parent / "fixtures" / "abacus"
LOG = (FIXTURES / "scf" / "running_scf.log").read_text()


class FakeFolder:
    """Retrieved folder holding ``name -> bytes``."""

    def __init__(self, files):
        self.files = files

    def list_object_names(self):
        return sorted({name.split("/")[0] for name in self.files})

    def open(self, name, mode="rb"):
        if name not in self.files:
            raise FileNotFoundError(name)
        return io.BytesIO(self.files[name])


def fake_calc(log_name=None, misc=None, output_structure=True):
    files = {} if log_name is None else {log_name: LOG.encode()}
    atoms = read_structure(FIXTURES / "scf" / "STRU")
    outputs = {"retrieved": FakeFolder(files), "misc": SimpleNamespace(get_dict=lambda: misc or {})}
    if output_structure:
        outputs["structure"] = SimpleNamespace(get_ase=lambda: atoms)
    return SimpleNamespace(outputs=SimpleNamespace(**outputs), inputs=SimpleNamespace(structure=SimpleNamespace(get_ase=lambda: atoms)))


def summary_of(calc):
    summary = {"exit_status": 0, "calc_type": None, "total_energy": None}
    enrich_abacus_summary(summary, calc)
    return summary


@pytest.mark.parametrize("log_name", ["running_scf.log", "OUT.aiida/running_scf.log"])
def test_abacus_summary_prefers_output_nodes_and_reads_the_log(log_name):
    calc = fake_calc(
        log_name,
        misc={
            "total_energy": "-1.5",
            "fermi_level": 1.25,
            "final_forces": [[0.0, 0.0, 0.0]],
            "force_unit": "eV/Angstrom",
        },
    )

    summary = summary_of(calc)

    assert summary["total_energy"] == -1.5
    assert summary["fermi_energy"] == 1.25
    assert summary["final_forces"] == [[0.0, 0.0, 0.0]]
    assert summary["final_stress"] is None
    assert summary["calc_type"] == "scf"
    assert summary["bandgap"] == pytest.approx(0.6368515574)
    assert summary["scf_iterations_total"] == 6
    assert summary["ionic_steps"] == 1
    assert summary["scf_iterations_last"] == 6
    assert summary["scf_converged"] is True
    assert summary["relaxation_converged"] is None
    assert summary["chemical_formula"] == "Si"
    assert summary["composition_n_atoms"] == "Si|2"
    assert summary["exit_status"] == 0


def test_abacus_summary_falls_back_to_the_log_and_the_input_structure():
    summary = summary_of(fake_calc("running_relax.log", output_structure=False))

    assert summary["total_energy"] == pytest.approx(-229.6543583197)
    assert summary["fermi_energy"] == pytest.approx(6.6855485577)
    assert len(summary["final_forces"]) == 2
    assert summary["chemical_formula"] == "Si"


def test_abacus_summary_without_retrieved_log_keeps_the_node_values():
    summary = summary_of(fake_calc(misc={"total_energy": "-2.0"}, output_structure=False))

    assert summary["total_energy"] == -2.0
    assert summary["chemical_formula"] == "Si"
    assert summary["fermi_energy"] is None
    assert summary["scf_iterations_total"] is None
    assert summary["ionic_steps"] is None
