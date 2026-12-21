import csv
import json
import os
from datetime import datetime
from pathlib import Path

import pytest
from click.testing import CliRunner

from dft_organizer.cli.report_cli import cli
from dft_organizer.reporting import _skip_error_row


def test_zero_min_distance_is_a_csv_exception_only(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    xml = root / "out.xml"
    xml.write_bytes((Path(__file__).parent / "fixtures/fleur/out.xml").read_bytes())
    stamp = datetime(2026, 12, 18, 23, 59, 59).timestamp()
    os.utime(xml, (stamp, stamp))
    for label, flags in [
        ("strict", []),
        ("relaxed", ["--allow-zero-min-distance"]),
        ("confirmed", ["--allow-zero-min-distance", "--require-scf-convergence"]),
    ]:
        out = tmp_path / label
        result = CliRunner().invoke(
            cli,
            [
                "--combined",
                "--path",
                str(root),
                "--skip-errors",
                "--from-date",
                "2026-12-18",
                "--to-date",
                "2026-12-18",
                "--output-dir",
                str(out),
                *flags,
            ],
        )
        assert result.exit_code == 0, result.exception
        (row,) = json.loads(next(out.glob("summary_*.json")).read_text())
        assert row["exit_status"] is None and row["scf_converged"] is None
        assert row["scf_min_distance"] == 0
        assert bool(list(out.glob("summary_*.csv"))) == (label == "relaxed")
        if label == "relaxed":
            with next(out.glob("summary_*.csv")).open() as stream:
                (record,) = csv.DictReader(stream)
            assert record["exit_status"] == ""


@pytest.mark.parametrize(
    "change",
    [
        {"exit_status": 1},
        {"scf_min_distance": None},
        {"scf_min_distance": 1e-8},
        {"program_finished": False},
        {"total_energy": None},
        {"duration": float("nan")},
        {"scf_converged": False},
        {"engine": "crystal"},
    ],
)
def test_zero_override_keeps_other_failures_excluded(change):
    row = dict(
        engine="fleur",
        exit_status=None,
        scf_min_distance=0,
        program_finished=True,
        total_energy=-1,
        duration=1,
        scf_converged=None,
    )
    assert _skip_error_row({**row, **change}, allow_zero_min_distance=True)


def test_combined_db_joins_by_pk_and_drops_only_linked_children():
    pytest.importorskip("aiida")
    from dft_organizer.aiida.reporting import merge_phonon_rows

    rows = [dict(pk=i, uuid=str(i), chemical_formula="TaP") for i in range(1, 5)]
    phonons = [dict(pk=1, phonopy_uuid="3", n_imaginary=2), dict(pk=2, n_imaginary=0)]
    a, b, c = merge_phonon_rows(rows, phonons)
    assert (a["match_uuid"], a["n_imaginary"]) == ("3", 2)
    assert (b["match_uuid"], b["n_imaginary"]) == ("2", 0)
    assert c["pk"] == 4 and "n_imaginary" not in c


def test_large_xml_preserves_summary_and_detects_truncation(tmp_path, monkeypatch):
    from dft_organizer.fleur_parser import summary

    xml = tmp_path / "out.xml"
    data = (Path(__file__).parent / "fixtures/fleur/out.xml").read_bytes()
    start = data.index(b"<iteration ")
    end = data.index(b"</iteration>", start) + len(b"</iteration>")
    step = data[start:end]
    data = (
        data[:start]
        + b" " * 2_000_000
        + b"".join(
            step.replace(b'"  450"', f'"  {number}"'.encode())
            for number in range(446, 451)
        )
        + data[end:]
    )
    xml.write_bytes(data)
    assert summary._summary_xml(xml).count(b"<iteration ") == 3
    actual = summary.parse_fleur_out_xml(xml)
    with monkeypatch.context() as patch:
        patch.setattr(summary, "_summary_xml", lambda path: None)
        expected = summary.parse_fleur_out_xml(xml)
    for key in (
        "total_energy",
        "scf_iterations_last",
        "scf_residual",
        "program_finished",
    ):
        assert actual[key] == expected[key]
    xml.write_bytes(data[:-100])
    assert summary._summary_xml(xml) is None
