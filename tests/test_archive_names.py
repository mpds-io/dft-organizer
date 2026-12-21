import re

import pytest

from dft_organizer.archive import archive_and_save
from dft_organizer.sevenzip import archive_folder_name, extract_7z


def test_fleur_archive_preserves_distinct_runs(tmp_path):
    root = tmp_path / "FLEUR runs"
    runs = ["Fe O", "Fe_O", r"Fe\O", "Fe:O", "Fe\tO"]
    for run in runs:
        folder = root / run / "SCF"
        folder.mkdir(parents=True)
        (folder / "out.xml").write_text(run)

    archive_and_save(root, make_report=False)
    (archive,) = tmp_path.glob("*.7z")
    assert archive.name == "FLEUR runs.7z"  # Monitor looks up the original basename.
    target = tmp_path / "unpacked"
    assert extract_7z(archive, target)
    outputs = list(target.glob("*/SCF/out.xml"))
    assert sorted(path.read_text() for path in outputs) == sorted(runs)
    assert all(re.fullmatch(r"[A-Za-z0-9_.-]+", path.name) for path in target.iterdir())
    assert (target / "Fe_O/SCF/out.xml").is_file()
    assert (root / "Fe O/SCF/out.xml").is_file()


@pytest.mark.parametrize("label", ["", ".", "..", "../../Fe O", "/Fe/O", r"Fe\O"])
def test_label_is_one_directory(label):
    name = archive_folder_name(label)
    assert name not in ("", ".", "..")
    assert re.fullmatch(r"[A-Za-z0-9_.-]+", name)


def test_aiida_archive_matches_readme(tmp_path, monkeypatch):
    pytest.importorskip("aiida_crystal_dft")
    from dft_organizer.aiida import export

    def copy_output(label, uuid, folder):
        (folder / "out.xml").write_text(label)
        return True

    monkeypatch.setattr(export, "_ensure_aiida", lambda: None)
    monkeypatch.setattr(
        export, "_get_structure_metadata", lambda uuid: ("Fe/O 2", 12, "mP4")
    )
    monkeypatch.setattr(export, "get_files", copy_output)
    assert export.export_system([("FLEUR", "uuid")], tmp_path)
    (archive,) = tmp_path.iterdir()
    assert " " not in archive.name
    assert extract_7z(archive, tmp_path)
    assert archive.name in (tmp_path / "README.txt").read_text()
    assert export._archive_stem("Si", 227, "cF8") == "Si_227_cF8"


def test_esdd_displacement_labels(tmp_path):
    root = tmp_path / "Si_227_cF8"
    runs = [
        "Fleur forces calculation 99",
        "forces calculation",
        "forces calculation_99",
        "Abacus forces calculation 01",
        "base scf: fleur run 1",
    ]
    for run in runs:
        (root / run).mkdir(parents=True)
        (root / run / "out.xml").write_text(run)
    archive_and_save(root, make_report=False, aiida=True)
    target = tmp_path / "unpacked"
    assert extract_7z(tmp_path / "Si_227_cF8.7z", target)
    names = {(d / "out.xml").read_text(): d.name for d in target.iterdir()}
    forces = re.compile(r"^(?:fleur\s+forces\b|forces calculation(?:_\d+)*$)", re.I)
    assert all(forces.search(names[run]) for run in runs[:3])
    assert names[runs[3]].casefold().startswith("abacus forces")
    assert re.fullmatch(r"base_scf_fleur_run_1_[a-f0-9]+", names[runs[4]])


def test_dos_export_omits_retrieved_readme(tmp_path, monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("aiida_crystal_dft")
    from dft_organizer.aiida import export

    source = tmp_path / "retrieved"
    source.mkdir()
    names = ["Local.1", "out.xml", "README.txt"]
    for name in names:
        (source / name).write_text(name)
    repo = SimpleNamespace(list_object_names=lambda: names, open=lambda name, mode: (source / name).open(mode))
    calc = SimpleNamespace(uuid="run", outputs=SimpleNamespace(retrieved=repo))
    monkeypatch.setattr(export, "_ensure_aiida", lambda: None)
    monkeypatch.setattr(export, "load_node", lambda uuid: calc)

    assert export.get_files("TRANSPORT", calc.uuid, tmp_path)
    folder = tmp_path / "TRANSPORT" / calc.uuid
    assert (folder / "Local.1").read_text() == "Local.1"
    assert (folder / "out.xml").is_file()
    assert not (folder / "README.txt").exists()
