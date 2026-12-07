"""The campaign builder works with profiles that lack campaign nodes."""

import sys
from types import SimpleNamespace

import pytest
from aiida.common.exceptions import NotExistent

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
