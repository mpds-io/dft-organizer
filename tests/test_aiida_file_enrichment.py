from datetime import datetime
from types import SimpleNamespace

import pytest
from ase.build import bulk

aiida = pytest.importorskip("aiida")
from aiida import orm
from dft_organizer.aiida.reporting import _spglib_from_attrs
from dft_organizer.reporting import enrich_with_aiida_data


def test_aiida_converts_cartesian_sites_and_preserves_file_fallback(monkeypatch):
    atoms = bulk("Ti", "hcp", a=2.95, c=4.69)
    attrs = {
        "cell": atoms.cell.array.tolist(),
        "sites": [{"kind_name": "Ti", "position": pos.tolist()} for pos in atoms.positions],
        "kinds": [{"name": "Ti", "symbols": ["Ti"]}],
    }
    assert _spglib_from_attrs(attrs) == 194
    inputs = SimpleNamespace(structure=SimpleNamespace(get_ase=lambda: atoms))
    node = SimpleNamespace(pk=42, inputs=inputs, ctime=datetime(2026, 1, 1), computer=None)
    monkeypatch.setattr(aiida, "load_profile", lambda: None)
    monkeypatch.setattr(orm, "load_node", lambda uuid: node)
    row = {"uuid": "calculation"}
    enrich_with_aiida_data([row])
    assert row["space_group"] == 194
    node.inputs = SimpleNamespace()
    row = {"uuid": "calculation", "space_group": 224}
    enrich_with_aiida_data([row])
    assert row["space_group"] == 224
