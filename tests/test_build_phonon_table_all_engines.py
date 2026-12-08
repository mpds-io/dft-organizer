"""Regression tests for the three-engine campaign builder."""

import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from aiida.common.exceptions import NotExistent
from phonopy.structure.atoms import PhonopyAtoms

from scripts import build_phonon_table_all_engines as builder


@pytest.mark.parametrize("with_yalo3", [False, True])
def test_campaign_inputs_are_required_only_for_selected_yalo3(
    monkeypatch, tmp_path, with_yalo3
):
    node = SimpleNamespace(pk=42)
    row = {
        "pk": 42,
        "chemical_formula": "YAlO3" if with_yalo3 else "GaP",
        "engine": "abacus",
    }

    def load_node(uuid):
        if with_yalo3 and uuid == builder.YALO3_UUID:
            return node
        raise NotExistent(uuid)

    reports = []
    monkeypatch.setattr("aiida.load_profile", lambda: None)
    monkeypatch.setattr("aiida.orm.load_node", load_node)
    monkeypatch.setattr(
        "dft_organizer.phonon_utils.scan_phonon_workchains", lambda **kwargs: [row]
    )
    monkeypatch.setattr(
        "dft_organizer.aiida.reporting.save_aiida_phonon_reports",
        lambda rows, output_dir: reports.append((rows, output_dir)),
    )
    monkeypatch.setattr(sys, "argv", ["build_table", "--output-dir", str(tmp_path)])

    if with_yalo3:
        with pytest.raises(SystemExit, match="--yalo3-fc"):
            builder.main()
        assert reports == []
    else:
        assert builder.main() == 0
        assert reports == [([row], tmp_path)]


@pytest.mark.parametrize("process_attributes", [{}, {"exit_status": 0}])
def test_manual_catio3_row_accepts_data_and_process_nodes(monkeypatch, process_attributes):
    monkeypatch.delenv("MPDS_KEY", raising=False)
    timestamp = datetime(2026, 10, 1, tzinfo=timezone.utc)
    fc_node = SimpleNamespace(
        pk=42,
        label="CaTiO3 force constants",
        ctime=timestamp,
        mtime=timestamp,
        **process_attributes,
    )
    unitcell = PhonopyAtoms(
        symbols=["Si"], cell=5 * np.eye(3), scaled_positions=[[0, 0, 0]]
    )
    phonon = SimpleNamespace(
        unitcell=unitcell,
        supercell_matrix=np.eye(3, dtype=int),
        force_constants=np.zeros((1, 1, 3, 3)),
        produce_force_constants=lambda: None,
    )
    phonopy_data = SimpleNamespace(get_phonopy_instance=lambda: phonon)

    row = builder.manual_catio3_fleur_row(
        phonopy_data, fc_node, t_max=1000, t_step=100, t_min=0, method="custom", t_eval=300
    )

    assert row["pk"] == fc_node.pk
    assert row["engine"] == "fleur"
    assert row["exit_status"] == process_attributes.get("exit_status")
