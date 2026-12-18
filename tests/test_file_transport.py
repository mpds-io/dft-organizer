import csv
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
from click.testing import CliRunner

from dft_organizer.cli.report_cli import cli
from dft_organizer.crystal_parser.summary import crystal_properties
from dft_organizer.crystal_parser.transport import transport_summary
from dft_organizer.fleur_parser.seebeck import read_dos, file_seebeck

FIXTURES = Path(__file__).parent / "fixtures"


def report(tmp_path, *args):
    out = tmp_path / "result"
    result = CliRunner().invoke(
        cli,
        [
            "--no-aiida",
            "--combined",
            "--path",
            str(tmp_path),
            "--output-dir",
            str(out),
            "--calc-type",
            "transport",
            *args,
        ],
    )
    assert result.exit_code == 0, result.exception
    return json.loads(next(out.glob("summary*.json")).read_text())


def test_crystal_transport_stage(tmp_path):
    shutil.copy(
        FIXTURES / "crystal/combined_prop_OUTPUT_prop", tmp_path / "OUTPUT_prop"
    )
    (tmp_path / "KAPPA.DAT").write_text(
        "# 1 [Alpha K]\n0 298 4 1 0 0 2 0 3\n# 1 [Beta K]\n0 298 4 4 0 0 5 0 6\n"
    )
    (tmp_path / "SEEBECK.DAT").write_text("# header only\n")
    (row,) = report(tmp_path)
    assert row["exit_status"] == 0
    assert row["electronic_thermal_conductivity_w_mk"] == 7
    assert "SEEBECK.DAT" in row["transport_warning"]
    with next((tmp_path / "result").glob("transport*.csv")).open() as stream:
        assert [x["channel"] for x in csv.DictReader(stream)] == ["alpha", "beta"]


def test_transport_units_and_point_alignment(tmp_path):
    (tmp_path / "SEEBECK.DAT").write_text("0 300 1 1D-6 0 0 0 2D-6 0 0 0 3D-6\n")
    (tmp_path / "KAPPA.DAT").write_text("0 600 1 5 0 0 1 0 3\n")
    (tmp_path / "SIGMA.DAT").write_text("0 300 1 2 0 0 3 0 4\n")
    (tmp_path / "SIGMAS.DAT").write_text("0 300 1 3 0 0 4 0 5\n")
    (tmp_path / "POWER.DAT").write_text("0 300 1e-6 0 0 0 1e-6 0 0 0 1e-6\n")
    (tmp_path / "TDF.DAT").write_text("1 2 3 4 5 6 7\n")
    data = transport_summary(tmp_path)
    assert data["seebeck_coefficient_uvk"] == pytest.approx(2)
    assert data["electrical_conductivity_s_m"] == 3
    assert data["sigma_seebeck_a_mk"] == 4
    assert data["power_factor_w_mk2"] == pytest.approx(1e-6)
    assert "electronic_thermal_conductivity_w_mk" not in data
    assert len(data["transport_details"]) == 6
    assert data["transport_details"][-1]["yx"] == 3


def test_lattice_tensor(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "kappa-m111.hdf5", "w") as h:
        h["temperature"] = [100, 300]
        h["kappa"] = [[7] * 6, [1, 2, 3, 4, 5, 6]]
    (tmp_path / "phono3py.yaml").write_text("unit_cell: {points: [{symbol: Si}]}")
    (row,) = report(tmp_path)
    assert row["lattice_thermal_conductivity_w_mk"] == 2
    assert row["transport_details"][1]["xy"] == 6
    assert row["chemical_formula"] == "Si"


def test_invalid_dos(tmp_path):
    (tmp_path / "Local.1").write_text("-1 1\n0 1\n1 1\n")
    (tmp_path / "inp.xml").write_text('<input><magnetism jspins="2"/></input>')
    with pytest.raises(ValueError, match="second spin"):
        read_dos(tmp_path)
    (tmp_path / "Local.2").write_text("-1 2\n0 1\n2 1\n")
    with pytest.raises(ValueError, match="grids"):
        read_dos(tmp_path)
    with pytest.raises(ValueError, match="temperature"):
        file_seebeck(tmp_path, {"temperature_k": 0})


def test_file_dos_cli(tmp_path):
    xml = (FIXTURES / "fleur/out.xml").read_text()
    (tmp_path / "out.xml").write_text(xml.replace('<output dos="F"', '<output dos="T"'))
    grid = np.linspace(-1, 1, 201)
    np.savetxt(tmp_path / "Local.1", np.column_stack([grid, np.ones_like(grid)]))
    (tmp_path / "seebeck.json").write_text('{"doping_cm3":0,"temperature_k":100}')
    (row,) = report(tmp_path, "--seebeck-temperature", "300")
    assert row.get("seebeck_coefficient_uvk") == pytest.approx(0, abs=1e-6), row.get(
        "transport_error"
    )
    assert row["exit_status"] == 0
    assert row["temperature_k"] == 300
    assert json.loads(row["seebeck_parameters_source"])["doping_cm3"] == "file"


def test_extra_properties():
    row = crystal_properties(
        {"elastic": {"K": 12.3456}, "phonons": {"zpe": 0.4, "td": {"t": [300]}}}
    )
    assert row["elastic_K"] == 12.3456
    assert row["crystal_zpe_ev"] == 0.4
    assert row["crystal_properties"]["td"]["t"] == [300]


def test_crystal_spectra_mixed_blocks(tmp_path):
    from dft_organizer.crystal_parser.spectra import side_properties

    path = tmp_path / "fort.25"
    path.write_text("""-%-0BAND 2 1 0.00000E+00 1.32237E-01-3.08269E-01
-4.88534E+01 1.19223E+00
0 0 0 4 0 4
-1.00000E+00-2.00000E+00
-%-0DOSS 1 2 0.00000E+00 1.66012E-01-1.46404E-01
0 0
1 0 0 0 0 0
1 2
""")
    row = side_properties(tmp_path)
    assert row["band_blocks"] == row["doss_blocks"] == 1
    assert row["crystal_spectra"]["fort.25"][0]["values"] == [[-1.0, -2.0]]
    path.write_text(path.read_text()[:-3])
    assert "properties_warning" in side_properties(tmp_path)


def test_dos_parameters_export():
    pytest.importorskip("aiida")
    from types import SimpleNamespace
    from dft_organizer.aiida.export import _dos_parameters

    wc = SimpleNamespace(
        process_type="FleurDOSLocalWorkChain",
        inputs=SimpleNamespace(
            seebeck_parameters=SimpleNamespace(
                get_dict=lambda: {"temperature": 298.0, "fermi_energy_ev": 0.1}
            )
        ),
        outputs=SimpleNamespace(),
    )
    assert _dos_parameters(SimpleNamespace(caller=wc)) == dict(
        temperature_k=298.0, fermi_energy_ev=0.1
    )


def test_crystal_retrieved_transport(tmp_path, monkeypatch):
    pytest.importorskip("aiida")
    from types import SimpleNamespace
    from dft_organizer.aiida import reporting

    (tmp_path / "KAPPA.DAT").write_text("0 300 1 5 0 0 1 0 3\n")
    repo = SimpleNamespace(
        list_object_names=lambda: ["KAPPA.DAT"],
        open=lambda name, mode: (tmp_path / name).open(mode),
    )
    monkeypatch.setattr(
        reporting,
        "load_node",
        lambda u: SimpleNamespace(outputs=SimpleNamespace(retrieved=repo)),
    )
    row = dict(calc_type="scf", uuid="x", mpds_id="MgO")
    reporting._enrich_crystal_extras([row], ["x"])
    assert row["calc_type"] == "transport"
    assert row["electronic_thermal_conductivity_w_mk"] == 3


def test_scf_ignores_stale_local(tmp_path):
    shutil.copy(FIXTURES / "fleur/out.xml", tmp_path / "out.xml")
    (tmp_path / "Local.1").write_text("stale")
    from dft_organizer.reporting import scan_calculations

    rows, *_ = scan_calculations(tmp_path, verbose=False)
    assert rows[0]["calc_type"] != "transport"
    assert "transport_error" not in rows[0]
