from __future__ import annotations

import os
import warnings
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID
import math

import json
import polars as pl

import pg8000
import numpy as np

from dft_organizer.abacus_parser import (
    AbacusUnavailableError, find_abacus_log, parse_abacus_output, require_abacus,
)
from dft_organizer.json_utils import json_safe
from dft_organizer.crystal_parser.transport import TRANSPORT_FILES
from dft_organizer.aiida_utils import extract_uuid_from_path
from dft_organizer.phonopy_files import force_constants_summary
from dft_organizer.phonopy_qpoints import append_details, qpoints_summary, register_calculation
from dft_organizer.structures import get_space_group_robust, nullify_right_angles
from dft_organizer.utils import detect_engine, get_table_string
from dft_organizer.pricing import get_cost
from dft_organizer.crystal_parser import (
    parse_crystal_output,
    is_properties_output,
    refine_crystal_properties_type,
    make_report as make_report_crystal,
    print_report as print_report_crystal,
    save_report as save_report_crystal,
)
from dft_organizer.crystal_parser.properties.phonon import parse_crystal_phonons
from dft_organizer.fleur_parser import (
    parse_fleur_output,
    make_report as make_report_fleur,
    print_report as print_report_fleur,
    save_report as save_report_fleur,
    parse_phonon_output as parse_phonon_output_fleur,
)



if TYPE_CHECKING:
    from aiida.orm import StructureData


def _get_structure_from_uuid(uuid: str) -> StructureData:
    """Upload StructureData node by UUID"""
    from aiida.orm import StructureData, load_node

    node = load_node(uuid)
    if isinstance(node, StructureData):
        return node
    if hasattr(node, "outputs") and "structure" in node.outputs:
        out = node.outputs["structure"]
        if isinstance(out, StructureData):
            return out
    raise ValueError(f"Node {uuid} does not provide a StructureData")


def structure_displacement_ase(atoms_init, atoms_final) -> dict:
    pos_init = atoms_init.get_positions()
    pos_final = atoms_final.get_positions()
    if pos_init.shape != pos_final.shape:
        raise ValueError("Initial and final structures have different sizes/order")
    disp = pos_final - pos_init
    sq = np.sum(disp**2, axis=1)
    sum_sq = float(np.sum(sq))
    rmsd = float(np.sqrt(np.mean(sq)))
    return {"sum_sq_disp": sum_sq, "rmsd_disp": rmsd}


def enrich_with_aiida_data(summary_store: list[dict[str, Any]]) -> None:
    """Add pk, space_group, cost_eur from AiiDA CalcJobNode.

    For each summary with a uuid:
    - Load CalcJobNode, get .pk
    - Get input structure → spglib → space_group number
    - Get computer name → cloud rate → cost = duration * rate
    Skips if uuid missing or node not loadable (sets fields to None).
    Modifies summary_store in-place.
    """
    from aiida import load_profile as load_aiida_profile
    from aiida.orm import load_node

    from dft_organizer.aiida.reporting import _extract_mpds_id_from_provenance

    load_aiida_profile()

    for summary in summary_store:
        calc_uuid = summary.get("uuid")
        if not calc_uuid:
            continue

        summary["pk"] = None
        summary.setdefault("space_group", None)
        summary["cost_eur"] = None
        summary.setdefault("calc_date", None)
        summary["mpds_id"] = None

        try:
            calc = load_node(calc_uuid)
        except Exception:
            continue

        summary["pk"] = calc.pk
        summary["calc_date"] = calc.ctime.strftime("%Y-%m-%d %H:%M:%S")

        try:
            struct = calc.inputs.structure
            ase_atoms = struct.get_ase()
            sg = get_space_group_robust(
                ase_atoms.cell,
                ase_atoms.get_scaled_positions(),
                ase_atoms.get_atomic_numbers(),
            )
            if sg is not None:
                summary["space_group"] = sg
        except Exception:
            pass

        try:
            mpds_id = _extract_mpds_id_from_provenance(calc)
            if mpds_id:
                summary["mpds_id"] = mpds_id
        except Exception:
            pass

        try:
            duration = summary.get("duration")
            cost = get_cost(duration, calc.computer.label if calc.computer else "", provider="hetzner")
            if cost is not None:
                summary["cost_eur"] = cost
        except Exception:
            pass

        if summary.get("engine") == "fleur":
            try:
                seebeck = _fetch_fleur_seebeck(calc)
                if seebeck:
                    summary.update(seebeck)
            except Exception:
                pass


def _fetch_fleur_seebeck(calc) -> dict | None:
    """Walk up caller chain from a FLEUR CalcJobNode to find
    FleurDOSLocalWorkChain and extract Seebeck data."""
    node = calc
    while node is not None:
        ptype = getattr(node, 'process_type', '') or ''
        if 'FleurDOSLocalWorkChain' in ptype:
            try:
                sd = node.outputs.output_seebeck.base.attributes.all
                pd = node.outputs.output_dos_local_wc_para.base.attributes.all
                return {
                    "seebeck_coefficient_uvk": sd.get("seebeck_coefficient_uvk"),
                    "mu_ev": sd.get("mu_ev"),
                    "temperature_k": pd.get("temperature_k"),
                    "seebeck_source": "aiida",
                    "seebeck_parameters_source": "workchain",
                    **{k: pd.get(k) for k in ("carrier_type", "doping_cm3", "dos_integral",
                                             "N_0K", "spin_polarized")},
                }
            except Exception:
                return None
        node = getattr(node, 'caller', None)
    return None


def enrich_fleur_with_displacement(summary_store: list[dict[str, Any]]) -> None:
    """
    For each summary with engine='fleur' ​​and field 'uuid' (CalcJobNode FLEUR):
    - Builds a tree around the CalcJob;
    - Finds the first and last StructureData by pk;
    - Calculates the coordinate offset between them;
    - Adds to the summary:
    'first_struct_uuid', 'last_struct_uuid',
    'sum_sq_disp', 'rmsd_disp',
    Modifies summary_store in-place.
    """
    if not any(row.get("engine") == "fleur" for row in summary_store):
        return
    from aiida import load_profile as load_aiida_profile
    from aiida.orm import load_node

    from dft_organizer.aiida.aiida_links_tree import (
        structure_endpoints,
        load_db_config,
    )

    load_aiida_profile()
    db_cfg = load_db_config()
    conn = pg8000.connect(**db_cfg)

    try:
        for summary in summary_store:
            if summary.get("engine") != "fleur":
                continue
            calc_uuid = summary.get("uuid")
            if not calc_uuid:
                continue

            summary["first_struct_uuid"] = None
            summary["last_struct_uuid"] = None
            summary["sum_sq_disp"] = None
            summary["rmsd_disp"] = None

            try:
                calc = load_node(calc_uuid)
            except Exception as e:
                print(f"Cannot load CalcJobNode {calc_uuid}: {e}")
                continue

            start_pk = calc.pk

            try:
                first_s_uuid, last_s_uuid = structure_endpoints(conn, start_pk)
            except Exception as e:
                print(f"Cannot build provenance tree for pk={start_pk}: {e}")
                continue

            if first_s_uuid is None or last_s_uuid is None:
                continue

            summary["first_struct_uuid"] = first_s_uuid
            summary["last_struct_uuid"] = last_s_uuid

            try:
                first_struct = _get_structure_from_uuid(first_s_uuid)
                last_struct = _get_structure_from_uuid(last_s_uuid)
                ase_first = first_struct.get_ase()
                ase_last = last_struct.get_ase()
                disp = structure_displacement_ase(ase_first, ase_last)
                summary["sum_sq_disp"] = round(disp["sum_sq_disp"], 2)
                summary["rmsd_disp"]   = round(disp["rmsd_disp"], 2)
            except Exception as e:
                print(f"Cannot compute displacement for CalcJob {calc_uuid}: {e}")
                continue

    finally:
        conn.close()


def _enrich_summary_with_phonons(
    summary: dict[str, Any],
    calc_dir: Path,
    phonon_store: list[dict[str, Any]],
    engine: str,
    allow_side_files: bool = True,
    phonon_cache: dict | None = None,
) -> None:
    """Detect phonon output files in the calculation directory, parse them,
    add compact phonon fields to ``summary`` in-place, and append detailed
    per-mode records to ``phonon_store``.

    When no phonon files are found (or the parser returns ``None``), the
    summary gets ``has_phonons=False`` and ``phonon_*`` fields set to ``None``,
    and nothing is appended to ``phonon_store``.
    """
    summary.setdefault("has_phonons", False)
    summary.setdefault("phonon_freq_min", None)
    summary.setdefault("phonon_freq_max", None)
    summary.setdefault("phonon_freq_mean", None)
    summary.setdefault("phonon_freq_std", None)
    summary.setdefault("phonon_n_imag", None)
    summary.setdefault("phonon_modes_count", None)
    summary.setdefault("temperature_k", 0.0)

    try:
        if engine == "crystal":
            path = Path(summary["output_path"])
            if phonon_cache is not None and path in phonon_cache:
                parsed = phonon_cache[path]
            else:
                parsed = parse_crystal_phonons(path, allow_side_files=allow_side_files)
        elif engine == "fleur":
            parsed = parse_phonon_output_fleur(calc_dir)
        else:
            parsed = None
    except Exception as e:
        print(f"Phonon parse error in {calc_dir}: {e}")
        parsed = None

    if not parsed:
        return

    summary["has_phonons"] = parsed.get("has_phonons", False)
    summary["phonon_freq_min"] = parsed.get("phonon_freq_min")
    summary["phonon_freq_max"] = parsed.get("phonon_freq_max")
    summary["phonon_freq_mean"] = parsed.get("phonon_freq_mean")
    summary["phonon_freq_std"] = parsed.get("phonon_freq_std")
    summary["phonon_n_imag"] = parsed.get("phonon_n_imag")
    summary["phonon_modes_count"] = parsed.get("phonon_modes_count")
    summary["temperature_k"] = parsed.get("temperature_k", 0.0)

    details = parsed.get("details") or []
    uuid = summary.get("uuid")
    formula = summary.get("chemical_formula")
    for d in details:
        record = {
            "uuid": uuid,
            "engine": engine,
            "chemical_formula": formula,
            # bind the frequency to the calculation row; source_file keeps
            # the provenance (the DAT file or None for OUTPUT text)
            "output_path": summary.get("output_path"),
            "source_file": parsed.get("source_file"),
            "q_point": d.get("q_point"),
            "branch_index": d.get("branch_index"),
            "frequency_thz": d.get("frequency_thz"),
            "is_imaginary": d.get("is_imaginary"),
            "temperature_k": d.get("temperature_k"),
            "modes_count": parsed.get("phonon_modes_count"),
        }
        phonon_store.append(record)


def scan_calculations(
    root_dir: Path,
    aiida: bool = False,
    verbose: bool = True,
    skip_errors: bool = False,
    calculation_type: str = "all",
    engine_type: str | None = None,
    phonon_path: Path | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    seebeck_params: dict | None = None,
) -> tuple[list[dict[str, Any]], dict, dict, list[dict[str, Any]]]:
    """
    Go through directory tree, parse outputs and generate error reports.

    Parameters:
    - root_dir: Path to the root directory to scan.
    - aiida: Whether to enrich with AiiDA data (pk, space_group, cost_eur, displacement).
            UUID is always extracted from path regardless of this flag.
    - verbose: Whether to print summaries to stdout.
    - skip_errors: Whether to skip entries with parsing errors or a non-zero
            exit_status in the summary.
    - calculation_type: Filter by calculation type: "all", "optimise", "scf", "properties".
    - engine_type: Filter by engine: None (all), "crystal", "fleur", or "abacus".

    Returns a 4-tuple ``(summary_store, error_dict_crystal, error_dict_fleur, phonon_store)``.
    """
    root_path = Path(root_dir).resolve()

    if engine_type == "abacus":
        require_abacus()
    abacus_unavailable = False
    valid_engines = {"crystal", "fleur", "abacus"}
    if engine_type is not None and engine_type not in valid_engines:
        raise ValueError(f"engine_type must be one of {valid_engines} or None, got: {engine_type!r}")

    summary_store: list[dict[str, Any]] = []
    error_dict_crystal: dict = {}
    error_dict_fleur: dict = {}
    phonon_store: list[dict[str, Any]] = []
    phonopy_files: list[Path] = []
    kappa_files = set()

    def collect_kappa(directory, names):
        if not aiida and not engine_type and calculation_type in ("all", "transport"):
            kappa_files.update(directory / name for name in names
                               if name.startswith("kappa") and name.endswith(".hdf5"))

    structure_rows = []
    calculations: dict[Path, list[dict]] = {}

    def in_period(path):
        day = datetime.fromtimestamp(path.stat().st_mtime).date().isoformat()
        return (not from_date or day >= from_date) and (not to_date or day <= to_date)

    for dirpath, dirnames, filenames in os.walk(root_path, topdown=False):
        current_dir = Path(dirpath)
        collect_kappa(current_dir, filenames)
        if not aiida and calculation_type == "transport" and "Local.1" not in filenames and TRANSPORT_FILES.isdisjoint(filenames):
            continue
        if "qpoints.yaml" in filenames and (current_dir / "qpoints.yaml").is_file():
            phonopy_files.append(current_dir / "qpoints.yaml")
        elif "force_constants.hdf5" in filenames and "phonopy.yaml" in filenames:
            phonopy_files.append(current_dir / "force_constants.hdf5")
        if not aiida and (from_date or to_date) and phonon_path is not None:
            outputs = [current_dir / name for name in filenames
                       if name in ("OUTPUT", "OUTPUT_prop", "out.xml", "out")
                       or name.startswith("running_") and name.endswith(".log")]
            if not any(f.is_file() and in_period(f) for f in outputs):
                continue
        abacus_log = find_abacus_log(current_dir, filenames)
        if abacus_log:
            if current_dir.name.startswith("OUT.") and find_abacus_log(
                current_dir.parent, [abacus_log.name]
            ):
                continue
            calc_dir = current_dir.parent if current_dir.name.startswith("OUT.") else current_dir
            if not abacus_unavailable:
                try:
                    summary = parse_abacus_output(abacus_log)
                except AbacusUnavailableError as exc:
                    warnings.warn(f"{exc} Skipping ABACUS logs and withholding attribution in affected groups.")
                    abacus_unavailable = True
            if abacus_unavailable:
                calculations.setdefault(calc_dir.parent, []).append({"abacus_unavailable": True})
                continue
            summary.update(
                engine="abacus",
                output_path=str(abacus_log),
                calc_date=datetime.fromtimestamp(abacus_log.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            )
            try:
                summary["uuid"] = str(UUID(extract_uuid_from_path(abacus_log, root_path)))
            except ValueError:
                pass  # Plain file archives need not follow the AiiDA UUID layout.
            register_calculation(calculations, summary, calc_dir)
            structure_rows.append(summary)
            if engine_type not in (None, "abacus"):
                continue
            if calculation_type not in ("all", summary["calc_type"]):
                continue
            summary_store.append(summary)
            if verbose:
                print(f"ABACUS OUTPUT FOUND IN {abacus_log}")
                print(get_table_string(summary))
            continue
        engine = detect_engine(filenames, current_dir)

        if engine == "crystal" and ("OUTPUT" in filenames or "OUTPUT_prop" in filenames):
            # A directory can hold two stages: the SCF OUTPUT and the OUTPUT_prop
            # of the separate properties run. Side DAT files belong to the stage
            # that created them.
            has_prop_stage = "OUTPUT_prop" in filenames
            stages = []
            if "OUTPUT" in filenames and not is_properties_output(current_dir / "OUTPUT"):
                # The DAT files of the directory belong to this SCF stage only
                # when it does not share the directory with an OUTPUT_prop
                stages.append((current_dir / "OUTPUT", False, not has_prop_stage))
            if has_prop_stage:
                stages.append((current_dir / "OUTPUT_prop", True, True))
            if not stages:
                stages.append((current_dir / "OUTPUT", True, True))

            for output_path, is_prop_stage, owns_side_files in stages:
                calc_type = "properties" if is_prop_stage else "scf"

                phonon_cache = {}
                summary = parse_crystal_output(output_path, phonon_cache=phonon_cache)

                if calc_type == "scf" and summary.get("optgeom") is True:
                    calc_type = "optimise"

                if calc_type == "properties":
                    calc_type = refine_crystal_properties_type(current_dir, output_path)
                elif calc_type == "scf":
                    refined = refine_crystal_properties_type(
                        current_dir, output_path, allow_side_files=owns_side_files
                    )
                    if refined != "properties":
                        calc_type = refined

                summary["output_path"] = str(output_path)
                summary["engine"] = engine
                summary["calc_type"] = calc_type
                summary["calc_date"] = datetime.fromtimestamp(output_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                uuid = extract_uuid_from_path(output_path, root_path)
                summary["uuid"] = uuid
                register_calculation(calculations, summary, current_dir)
                # Candidates of every engine are registered before the engine
                # filter, so a q-points file never sees a half of the group
                if engine_type and engine_type != "crystal":
                    continue
                if calculation_type != "all" and calc_type != calculation_type:
                    continue
                summary_store.append(summary)
                # Phonons come from the stage DAT files when they belong to
                # this stage, and from the MODES blocks of the OUTPUT itself
                # in any case
                _enrich_summary_with_phonons(
                    summary,
                    current_dir,
                    phonon_store,
                    engine="crystal",
                    allow_side_files=owns_side_files,
                    phonon_cache=phonon_cache,
                )
                if verbose:
                    print(f"{engine.upper()} OUTPUT FOUND IN {output_path}")
                    print(get_table_string(summary))

        elif engine == "fleur" and ("out" in filenames or "out.xml" in filenames):
            output_path = current_dir / ("out.xml" if "out.xml" in filenames else "out")
            summary = parse_fleur_output(output_path)
            summary.setdefault("temperature_k", 0.0)
            summary["output_path"] = str(output_path)
            summary["engine"] = engine
            fleur_modes = summary.get("fleur_modes", {})
            is_relax = isinstance(fleur_modes, dict) and fleur_modes.get("relax", False)
            has_disp = summary.get("sum_sq_disp") is not None and not (
                isinstance(summary.get("sum_sq_disp"), float) and math.isnan(summary.get("sum_sq_disp", 0))
            ) and float(summary.get("sum_sq_disp", 0)) > 0.001
            summary["calc_type"] = "optimise" if (is_relax or has_disp) else "scf"
            if (not aiida and "Local.1" in filenames and not is_relax
                    and isinstance(fleur_modes, dict) and fleur_modes.get("dos") is not False):
                summary["calc_type"] = "transport"
                if calculation_type in ("all", "transport") and engine_type in (None, "fleur"):
                    from .fleur_parser.seebeck import file_seebeck

                    try:
                        summary.update(file_seebeck(current_dir, seebeck_params))
                        if (fleur_modes.get("dos")
                                and summary.get("program_finished") is True
                                and summary.get("exit_status") is None
                                and summary.get("scf_converged") is not False):
                            summary.update(exit_status=0, exit_message="")
                    except Exception as exc:
                        summary["transport_error"] = str(exc)
                        summary["exit_status"] = 1
                        summary["exit_message"] = f"FLEUR transport: {exc}"
            summary.pop("fleur_modes", None)
            summary["calc_date"] = datetime.fromtimestamp(output_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            uuid = extract_uuid_from_path(output_path, root_path)
            if current_dir.parent.name == "TRANSPORT":
                try:
                    uuid = str(UUID(current_dir.name))
                except ValueError:
                    uuid = ""
            summary["uuid"] = uuid
            register_calculation(calculations, summary, current_dir)
            structure_rows.append(summary)
            if engine_type and engine_type != "fleur":
                continue
            if calculation_type != "all" and summary["calc_type"] != calculation_type:
                continue
            summary_store.append(summary)
            _enrich_summary_with_phonons(summary, current_dir, phonon_store, engine="fleur")
            if verbose:
                print(f"{engine.upper()} OUTPUT FOUND IN {output_path}")
                print(get_table_string(summary))

        if engine == "crystal":
            error_dict_crystal = make_report_crystal(
                current_dir, filenames, error_dict_crystal
            )
        elif engine == "fleur":
            error_dict_fleur = make_report_fleur(
                current_dir, filenames, error_dict_fleur
            )

    if calculation_type in ("all", "phonon", "transport") and phonon_path is not None and phonon_path.resolve() != root_path.resolve():
        for directory, _, names in os.walk(phonon_path):
            collect_kappa(Path(directory), names)
            if "qpoints.yaml" in names:
                phonopy_files.append(Path(directory) / "qpoints.yaml")
            elif "force_constants.hdf5" in names and "phonopy.yaml" in names:
                phonopy_files.append(Path(directory) / "force_constants.hdf5")
    if kappa_files:
        from .lattice_transport import kappa_summary

        for path in sorted(kappa_files):
            if path.is_file() and in_period(path):
                summary_store.append(kappa_summary(path))

    if calculation_type in ("all", "phonon"):
        from dft_organizer.phonopy_files import structure_candidates
        structures = None
        for path in sorted(set(phonopy_files)):
            if not aiida and not in_period(path):
                continue
            if path.name == "force_constants.hdf5":
                if structures is None:
                    structures = structure_candidates(structure_rows)
                row = force_constants_summary(path, structures)
                if engine_type and row.get("engine") != engine_type:
                    continue
            else:
                row = qpoints_summary(path, calculations.get(path.parent.parent, []))
            # Keep unattributed rows for diagnostics. A matched result belongs
            # to the engine determined from the complete group.
            if engine_type and row.get("engine") not in (None, engine_type):
                continue
            if "details" in row:
                append_details(row, phonon_store)
            summary_store.append(row)

    if phonon_path is not None:
        for row in summary_store:
            row["match_uuid"] = row.get("uuid")
    if aiida and summary_store:
        aiida_rows = [row for row in summary_store if row.get("engine") != "abacus"]
        if aiida_rows:
            enrich_fleur_with_displacement(aiida_rows)
            enrich_with_aiida_data(aiida_rows)

        for summary in summary_store:
            if summary.get("engine") == "fleur" and summary.get("calc_type") == "scf":
                sq = summary.get("sum_sq_disp")
                if sq is not None and not (isinstance(sq, float) and math.isnan(sq)) and float(sq) > 0.001:
                    summary["calc_type"] = "optimise"

    return summary_store, error_dict_crystal, error_dict_fleur, phonon_store


def find_calculation_by_uuid(root_dir: Path, uuid: str) -> Path:
    """Find calculation directory by UUID in AiiDA structure"""
    root_path = Path(root_dir).resolve()

    if not root_path.exists():
        raise FileNotFoundError(f"Directory does not exist: {root_path}")

    if len(uuid) < 4:
        raise ValueError(f"UUID too short: {uuid}")

    first_dir = uuid[:2]
    second_dir = uuid[2:4]
    calc_dir = uuid[4:]

    expected_path = root_path / first_dir / second_dir / calc_dir

    if expected_path.exists():
        return expected_path

    for dirpath, dirnames, filenames in os.walk(root_path):
        current_dir = Path(dirpath)
        extracted_uuid = extract_uuid_from_path(current_dir, root_path)
        if extracted_uuid == uuid:
            return current_dir

    raise FileNotFoundError(f"Calculation with UUID {uuid} not found in {root_path}")


def _passes_strict_filter(summary: dict) -> bool:
    """Strict inclusion filter for the CSV table.

    Drops a calculation when:
    - ``exit_status`` is present and non-zero (failed calc), or
    - ``chemical_formula`` is missing/empty (no usable structure).

    Dropped rows stay in the JSON dump and error reports for audit.
    """
    es = summary.get("exit_status")
    if es is not None and es != 0:
        return False
    if not summary.get("chemical_formula"):
        return False
    return True


def _skip_error_row(row: dict, allow_zero_min_distance: bool = False) -> bool:
    """A row --skip-errors drops from the CSV table: a failed calculation or
    a CRYSTAL/FLEUR row without a usable duration. The row still reaches the
    JSON and the error reports, so the reason stays visible."""
    exit_status = row.get("exit_status")
    if (allow_zero_min_distance and row.get("engine") == "fleur"
            and exit_status is None and row.get("scf_min_distance") == 0
            and row.get("program_finished") is True and row.get("scf_converged") is None
            and row.get("total_energy") is not None and math.isfinite(row["total_energy"])
            and row.get("duration") is not None and math.isfinite(row["duration"])):
        # Only relax CSV inclusion. Unknown SCF is never evidence for a link.
        return False
    if exit_status != 0:
        # None (unknown state) is not a confirmed success either
        return True
    if row.get("engine") in ("crystal", "fleur"):
        duration = row.get("duration")
        if isinstance(duration, float) and math.isnan(duration):
            return True
    return False


def _unconfirmed_scf_row(row: dict) -> bool:
    """A row --require-scf-convergence drops from the CSV: an SCF or an
    optimization whose electronic convergence is not confirmed. Stages that
    do not run an SCF of their own (properties, frequency calculations,
    Phonopy q-points) and rows without the field keep their place."""
    if row.get("calc_type") not in ("scf", "optimise") or "scf_converged" not in row:
        return False
    return row.get("scf_converged") is not True


def write_transport_csv(rows, save_dir, time_now):
    """Keep the complete grids of only the stages included in the CSV."""
    points = [
        {**{k: row.get(k) for k in ("uuid", "chemical_formula", "output_path")}, **point}
        for row in rows for point in row.get("transport_details", [])
    ]
    if points:
        pl.DataFrame(points, infer_schema_length=None).write_csv(
            save_dir / f"transport_{time_now}.csv"
        )


def save_reports(
    root_path: Path,
    summary_store: list[dict],
    error_dict_crystal: dict,
    error_dict_fleur: dict,
    phonon_store: list[dict] | None = None,
    output_dir: Path | None = None,
    strict_filter: bool = True,
    skip_errors: bool = False,
    require_scf_conv: bool = False,
    allow_zero_min_distance: bool = False,
) -> None:
    time_now = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    save_dir = Path(output_dir) if output_dir else root_path.parent
    save_dir = save_dir.resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    def _serialize_nested(v):
        if v is None:
            return ""
        return json.dumps(json_safe(v), allow_nan=False)

    csv_store = list(summary_store)
    if summary_store:
        # JSON keeps the full nested structure (cell, positions, ...) for audit.
        json_path = save_dir / f"summary_{time_now}.json"
        with open(json_path, "w") as f:
            json.dump(json_safe(summary_store), f, indent=2, default=str, allow_nan=False)
        print(f"Summary JSON saved to: {json_path}")

        if strict_filter:
            before = len(csv_store)
            csv_store = [s for s in csv_store if _passes_strict_filter(s)]
            dropped = before - len(csv_store)
            if dropped:
                print(f"Strict filter: dropped {dropped} rows (no formula or exit_status != 0) from CSV")
        if skip_errors:
            before = len(csv_store)
            csv_store = [s for s in csv_store if not _skip_error_row(s, allow_zero_min_distance)]
            dropped = before - len(csv_store)
            if dropped:
                print(f"Skip errors: dropped {dropped} failed rows from the CSV (kept in JSON and error reports)")
        if require_scf_conv:
            before = len(csv_store)
            csv_store = [s for s in csv_store if not _unconfirmed_scf_row(s)]
            dropped = before - len(csv_store)
            if dropped:
                print(f"SCF filter: dropped {dropped} rows without confirmed SCF convergence from the CSV (kept in JSON and error reports)")
        if not csv_store:
            print("No rows passed the strict filter; CSV not written.")
        else:
            # CSV: drop verbose/redundant keys (kept in JSON for audit).
            # cell -> a,b,c,alpha,beta,gamma columns; numbers/symbols ->
            # composition_n_atoms; positions too verbose.
            _CSV_NESTED = ["pbc", "bandgap", "space_group", "q_point", "crystal_properties"]
            _CSV_DROP_KEYS = {
                "techs_1_FMIXING", "techs_2", "optgeom", "num_opt_cycles",
                "MAXCYCLE", "TOLDEE", "TOLLDENS", "TOLLGRID", "SHRINK",
                "t1", "t5", "k", "H", "smear", "spin", "TOLINTEG",
                "positions", "cell", "numbers", "symbols", "mpds_id",
                "final_forces", "final_stress", "details", "transport_details", "crystal_spectra",
            }
            flat_summary = []
            for row in csv_store:
                try:
                    row = dict(row)
                    for dk in _CSV_DROP_KEYS:
                        row.pop(dk, None)
                    nullify_right_angles(row)
                    for k in _CSV_NESTED:
                        if k in row:
                            try:
                                row[k] = _serialize_nested(row[k])
                            except Exception:
                                row[k] = None
                    flat_summary.append(row)
                except Exception:
                    continue

            if flat_summary:
                df = pl.DataFrame(flat_summary, infer_schema_length=None)
                _drop_cols = {"positions", "cell", "numbers", "symbols", "mpds_id"}
                df = df.drop(
                    [col for col in df.columns if col in _drop_cols or (col not in {"exit_status", "scf_converged"} and df[col].null_count() == df.height)]
                )
                df.write_csv(save_dir / f"summary_{time_now}.csv")
                print(f"Summary CSV saved to: {save_dir / f'summary_{time_now}.csv'}")

    write_transport_csv(csv_store, save_dir, time_now)

    if phonon_store:
        # A UUID may be shared by multiple stages; only the output path
        # identifies the stage that survived the summary filters.
        csv_paths = {row["output_path"] for row in csv_store if row.get("output_path")}
        phonon_flat: list[dict] = []
        phonon_nested_keys = ["q_point"]
        for row in phonon_store:
            if row.get("output_path") not in csv_paths:
                continue
            try:
                row = dict(row)
                for k in phonon_nested_keys:
                    if k in row:
                        try:
                            row[k] = _serialize_nested(row[k])
                        except Exception:
                            row[k] = None
                phonon_flat.append(row)
            except Exception:
                continue
        if phonon_flat:
            try:
                phonon_df = pl.DataFrame(phonon_flat)
                phonon_csv = save_dir / f"phonon_summary_{time_now}.csv"
                phonon_df.write_csv(phonon_csv)
                print(f"Phonon summary CSV saved to: {phonon_csv}")
            except Exception as e:
                print(f"Failed to write phonon_summary CSV: {e}")

    abacus_errors = [
        f"{row['output_path']}: {row.get('exit_message') or row.get('structure_error')}"
        for row in summary_store
        if row.get("engine") == "abacus" and (row.get("exit_message") or row.get("structure_error"))
    ]
    if abacus_errors:
        report = save_dir / f"report_abacus_{time_now}.txt"
        report.write_text("\n".join(abacus_errors) + "\n", encoding="utf-8")
        print(f"ABACUS error report saved to: {report}")

    phonopy_errors = []
    for row in summary_store:
        if row.get("source") != "phonopy":
            continue
        reason = row.get("link_reason")
        message = row.get("exit_message") or (reason if reason not in ("matched", "matched_provenance") else None)
        if message:
            phonopy_errors.append(f"{row['output_path']}: {message}")
    if phonopy_errors:
        report = save_dir / f"report_phonopy_{time_now}.txt"
        report.write_text("\n".join(phonopy_errors) + "\n", encoding="utf-8")
        print(f"Phonopy q-point report saved to: {report}")

    # Failed calculations (exit_status != 0) carry an exit_message; fold them
    # into the engine error reports alongside the parse failures.
    for row in summary_store:
        message = row.get("exit_message")
        if not message:
            continue
        engine = row.get("engine")
        if engine == "crystal":
            error_dict_crystal.setdefault(message, []).append(row.get("output_path"))
        elif engine == "fleur":
            error_dict_fleur.setdefault(message, []).append(row.get("output_path"))

    if error_dict_fleur:
        print_report_fleur(error_dict_fleur)
        save_report_fleur(
            error_dict_fleur,
            save_dir / f"report_fleur_{time_now}.txt",
        )

    if error_dict_crystal:
        print_report_crystal(error_dict_crystal)
        save_report_crystal(
            error_dict_crystal,
            save_dir / f"report_crystal_{time_now}.txt",
        )


def generate_report_for_uuid(root_dir: Path, uuid: str) -> dict:
    """Generate report for a specific calculation by UUID"""
    try:
        calc_dir = find_calculation_by_uuid(root_dir, uuid)
        print(f"Found calculation at: {calc_dir}")

        filenames = [f.name for f in calc_dir.iterdir() if f.is_file()]

        error_dict = {}

        engine = detect_engine(filenames, calc_dir)

        if engine == "crystal":
            error_dict = make_report_crystal(str(calc_dir), filenames, {})
            output_file = calc_dir / "OUTPUT"
            parse_output = parse_crystal_output
            print_report = print_report_crystal
            save_report = save_report_crystal
        elif engine == "fleur":
            error_dict = make_report_fleur(str(calc_dir), filenames, {})
            output_file = calc_dir / "out"
            parse_output = parse_fleur_output
            print_report = print_report_fleur
            save_report = save_report_fleur
        else:
            print(f"Unknown engine detected for {calc_dir}")
            return None

        summary = None

        if output_file.exists():
            summary = parse_output(output_file)
            summary["output_path"] = str(output_file)
            summary["uuid"] = uuid
            summary["engine"] = engine
        else:
            print(f"Output file not found in {calc_dir}")
            summary = {
                "output_path": str(calc_dir),
                "uuid": uuid,
                "engine": engine,
                "error": "Output file not found",
            }

        print("\n" + "=" * 60)
        print(f"CALCULATION REPORT FOR UUID: {uuid}")
        print("=" * 60)

        if "error" not in summary:
            print(get_table_string(summary))

        print("\n--- ERROR REPORT ---")
        print_report(error_dict)
        print("=" * 60)

        root_path = Path(root_dir).resolve()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if summary:
            summary_file = root_path.parent / f"summary_uuid_{uuid}_{timestamp}.csv"
            df = pl.DataFrame([summary])
            df.write_csv(summary_file)
            print(f"\nSummary saved to: {summary_file}")

        error_report_file = root_path.parent / f"report_uuid_{uuid}_{timestamp}.txt"
        save_report(error_dict, str(error_report_file))
        print(f"Error report saved to: {error_report_file}")

        return summary

    except FileNotFoundError as e:
        print(f"Error: {e}")
        return None
    except Exception as e:
        print(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return None


def generate_reports_only(root_dir: Path, aiida: bool = False, skip_errors: bool = False, calculation_type: str = "all", output_dir: Path | None = None, engine_type: str | None = None, from_date: str | None = None, strict_filter: bool = True, require_scf_conv: bool = False,
                          allow_zero_min_distance: bool = False, phonon_path: Path | None = None,
                          to_date: str | None = None, seebeck_params: dict | None = None) -> None:
    """
    Scan a calculation tree, print a short summary to stdout
    and save a summary CSV plus error reports.

    Parameters:
    - output_dir: Directory to save CSV and reports. Defaults to /tmp/.
    - calculation_type: Filter by calculation type: "all", "optimise", "scf", "properties".
    - engine_type: Filter by engine: None (all), "crystal", "fleur", or "abacus".
    - from_date: Only include calculations modified on or after this date (YYYY-MM-DD).
    - strict_filter: When True (default), drop rows with exit_status != 0 or no
      chemical_formula from the CSV only (JSON keeps everything).
    - require_scf_conv: When True, also drop scf/optimise rows whose
      scf_converged is not True from the CSV only (JSON keeps everything).
    """
    root_path = Path(root_dir).resolve()
    if not root_path.exists():
        print(f"Directory does not exist: {root_path}")
        return

    save_dir = Path(output_dir) if output_dir else Path("/tmp")

    print("\n" + "=" * 60)
    print("GENERATING REPORTS FOR ALL CALCULATIONS")
    print("=" * 60 + "\n")

    summary_store, err_cr, err_fl, phonon_store = scan_calculations(
        root_path,
        aiida=aiida,
        verbose=True,
        skip_errors=skip_errors,
        calculation_type=calculation_type,
        engine_type=engine_type,
        phonon_path=phonon_path,
        seebeck_params=seebeck_params,
        from_date=from_date,
        to_date=to_date,
    )

    if (from_date or to_date) and summary_store:
        from datetime import datetime
        summary_store_all = list(summary_store)
        summary_store = [
            s for s in summary_store
            if s.get("calc_date") and (not from_date or s["calc_date"][:10] >= from_date)
            and (not to_date or s["calc_date"][:10] <= to_date)
        ]
        # The engine error reports honor the same date filter
        kept_ids = {id(s) for s in summary_store}
        dropped_dirs = {
            str(Path(s["output_path"]).parent)
            for s in summary_store_all
            if s.get("output_path") and id(s) not in kept_ids
        }
        for error_dict in (err_cr, err_fl):
            for message, paths in list(error_dict.items()):
                kept = [p for p in paths if str(Path(p)) not in dropped_dirs]
                if kept:
                    error_dict[message] = kept
                else:
                    error_dict.pop(message)

    save_reports(root_path, summary_store, err_cr, err_fl, phonon_store=phonon_store, output_dir=save_dir, strict_filter=strict_filter, skip_errors=skip_errors, require_scf_conv=require_scf_conv, allow_zero_min_distance=allow_zero_min_distance)

    print("\n" + "=" * 60)
    print("REPORTS GENERATION COMPLETE")
    print("=" * 60 + "\n")


if __name__ == "__main__":

    # summary_store, err_cr, err_fl, phonon_store = scan_calculations(Path("/data/aiida"), aiida=True, verbose=True)
    # root_path = Path("./")
    # save_reports(root_path, summary_store, err_cr, err_fl, phonon_store=phonon_store)

    generate_reports_only(Path("/root/projects/dft_organizer/dft_organizer/fleur_data_part"), aiida=True, skip_errors=True)
