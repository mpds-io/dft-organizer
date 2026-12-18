"""These tests also run in a base installation without AiiDA or ABACUS."""

import json
import shutil
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from click.testing import CliRunner

from dft_organizer.cli.report_cli import cli
from dft_organizer.json_utils import json_safe

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("incompatible", [False, True])
def test_optional_abacus_does_not_block_other_engines(tmp_path, monkeypatch, incompatible):
    parsers = None
    if incompatible:
        parsers = ModuleType("aiida_abacus.parsers")
        parsers.raw_parsers = ModuleType("raw_parsers")
    monkeypatch.setitem(sys.modules, "aiida_abacus.parsers", parsers)
    data = tmp_path / "data"
    output = tmp_path / "reports"
    for name in ("crystal", "fleur", "abacus", "phonopy"):
        (data / name).mkdir(parents=True)
    shutil.copy(FIXTURES / "crystal/optimise_converged_OUTPUT", data / "crystal/OUTPUT")
    shutil.copy(FIXTURES / "fleur/out.xml", data / "fleur")
    shutil.copy(FIXTURES / "abacus/relax_v310/running_cell-relax.log", data / "abacus")
    (data / "phonopy/qpoints.yaml").write_text(
        "nqpoint: 1\nnatom: 1\nreciprocal_lattice: [[1,0,0],[0,1,0],[0,0,1]]\n"
        "phonon:\n- q-position: [0,0,0]\n  band: [{frequency: 1}, {frequency: 2}, {frequency: 3}]\n"
    )
    args = ["--path", str(data), "--output-dir", str(output)]
    with pytest.warns(UserWarning, match="Skipping ABACUS"):
        result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, (result.output, result.exception)
    rows = json.loads(next(output.glob("summary_*.json")).read_text())
    assert {row["engine"] for row in rows} == {"crystal", "fleur", None}
    phonon = next(row for row in rows if row.get("source") == "phonopy")
    assert phonon["link_reason"] == "abacus_unavailable"
    assert phonon["linked_output_path"] is None
    assert not list(output.glob("phonon_summary_*.csv"))
    result = CliRunner().invoke(cli, args + ["--engine", "abacus"])
    assert result.exit_code != 0
    assert ".[abacus]" in result.output


def test_strict_json_preserves_numeric_types():
    raw = {"values": (np.float32("nan"), np.array([np.inf, -np.inf]), np.int64(2), np.bool_(True))}
    encoded = json.dumps(json_safe(raw), allow_nan=False)
    assert json.loads(encoded) == {"values": [None, [None, None], 2, True]}
    assert np.isnan(raw["values"][0])
