"""Read the q-point frequencies written by Phonopy and link them to a calculation.

Phonopy writes ``qpoints.yaml`` for the QPOINTS mode. The file holds the
frequencies at explicit q-points and the reciprocal lattice of the primitive
cell, but neither the chemical formula nor the engine that computed the forces.
The file is therefore reported together with the calculation it was computed
for, found among the calculations stored next to it.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from uuid import UUID

import numpy as np
import spglib
import yaml
from ase import Atoms
from ase.geometry import get_distances
from scipy.optimize import linear_sum_assignment

from dft_organizer.crystal_parser.properties.phonon import IMAG_THRESHOLD_THZ

# Relative tolerance for the ratio between a cell volume and the primitive cell volume
VOLUME_TOLERANCE = 0.01
LATTICE_LENGTH_RTOL = 0.001
LATTICE_ANGLE_ATOL_DEG = 0.1
SITE_TOLERANCE_ANGSTROM = 0.005
_SPGLIB_ERROR = getattr(spglib, "SpglibError", RuntimeError)


class IncompleteQpointsError(ValueError):
    """``qpoints.yaml`` declares more content than it actually holds."""

    def __init__(self, message: str):
        super().__init__(f"The q-point frequencies are incomplete: {message}")


def parse_qpoints(path: Path) -> dict | None:
    """Summarize a Phonopy ``qpoints.yaml``; returns None when it cannot be read.

    Raises ``IncompleteQpointsError`` when the file declares more entries than
    it actually holds, e.g. after an interrupted run."""
    try:
        data = yaml.safe_load(Path(path).read_text())
        points = data["phonon"]
        reciprocal = np.array(data["reciprocal_lattice"], dtype=float)
        nqpoint = data.get("nqpoint")
        natom = data.get("natom")
        if not isinstance(nqpoint, int) or isinstance(nqpoint, bool) or nqpoint <= 0:
            return None
        if not isinstance(natom, int) or isinstance(natom, bool) or natom <= 0:
            return None
        if not isinstance(points, list):
            return None
        if len(points) != nqpoint:
            raise IncompleteQpointsError(
                f"the file declares {nqpoint} q-points but holds {len(points)}"
            )
        expected_modes = 3 * natom
        details = []
        frequencies = []
        for point in points:
            position = point["q-position"]
            if not isinstance(position, list) or len(position) != 3:
                return None
            q_point = [float(value) for value in position]
            if not all(map(math.isfinite, q_point)):
                return None
            bands = point["band"]
            if not isinstance(bands, list):
                return None
            if len(bands) != expected_modes:
                raise IncompleteQpointsError(
                    f"{natom} atoms require {expected_modes} modes per q-point "
                    f"but a q-point holds {len(bands)}"
                )
            for branch, band in enumerate(bands, start=1):
                frequency = float(band["frequency"])
                if not math.isfinite(frequency):
                    return None
                imaginary = frequency < -IMAG_THRESHOLD_THZ
                details.append({
                    "q_point": q_point,
                    "branch_index": branch,
                    "frequency_thz": frequency,
                    "is_imaginary": imaginary,
                })
                frequencies.append(frequency)
    except IncompleteQpointsError:
        raise  # a truncated qpoints.yaml is incomplete, not unreadable
    except (OSError, RecursionError, OverflowError, ValueError, KeyError, TypeError, IndexError, yaml.YAMLError):
        return None
    if not frequencies or reciprocal.shape != (3, 3):
        return None
    if not np.isfinite(reciprocal).all():
        return None
    values = np.array(frequencies)
    try:
        with np.errstate(all="raise"):
            determinant = abs(np.linalg.det(reciprocal))
            if determinant <= 0 or not math.isfinite(determinant):
                return None
            volume = 1.0 / determinant
            primitive_lattice = np.linalg.inv(reciprocal).T
            if not np.isfinite(primitive_lattice).all():
                return None
    except (np.linalg.LinAlgError, FloatingPointError):
        return None
    return {
        "source_file": str(path),
        "has_phonons": True,
        "phonon_modes_count": len(points[0]["band"]),
        "phonon_n_imag": sum(detail["is_imaginary"] for detail in details),
        "phonon_freq_min": float(values.min()),
        "phonon_freq_max": float(values.max()),
        "phonon_freq_mean": float(values.mean()),
        "phonon_freq_std": float(values.std()),
        "details": details,
        "primitive_volume": volume,
        "primitive_lattice": primitive_lattice.tolist(),
    }


def register_calculation(calculations: dict, row: dict, directory: Path) -> None:
    """Remember a calculation as a possible reference for q-points stored next to it.

    Calculations without a chemical formula are kept when they are relaxations:
    their structure file may be missing, but a relaxation that did not finish
    must still keep the q-points unattributed.
    """
    if not row.get("chemical_formula") and row.get("calc_type") != "optimise":
        return
    calculations.setdefault(directory.parent, []).append(row)


def cell_volume(row: dict) -> float | None:
    """Volume of the cell described by the lattice parameters of a summary row."""
    try:
        a, b, c, alpha, beta, gamma = (float(row[key]) for key in ("a", "b", "c", "alpha", "beta", "gamma"))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(x) and x > 0 for x in (a, b, c, alpha, beta, gamma)):
        return None
    if max(alpha, beta, gamma) >= 180:
        return None
    cosines = [math.cos(math.radians(angle)) for angle in (alpha, beta, gamma)]
    ca, cb, cg = cosines
    radicand = 1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg
    volume = a * b * c * math.sqrt(max(0, radicand))
    return volume if math.isfinite(volume) and volume > 0 else None


def _candidate_pool(candidates: list[dict], primitive_volume: float | None):
    """
    Select compatible candidates before consulting the archived structure.

    A calculation qualifies when the volume of its cell is a whole multiple of
    the volume of the primitive cell reported by Phonopy. The relaxation of the
    group is the preferred attribution: when the group holds a relaxation that
    did not finish, nothing is attributed, even when its structure file is
    missing and its cell cannot be compared, because the phonon run has no
    optimized geometry to show for. Force calculations on supercells qualify as
    well as the calculation on the unit cell, so all qualifying calculations of
    the pool must share their formula and engine. Nothing is chosen when they
    do not.
    """
    if not primitive_volume or not math.isfinite(primitive_volume) or primitive_volume < 0:
        return [], "invalid_qpoints", "The primitive cell of qpoints.yaml could not be read"
    if any(row.get("abacus_unavailable") for row in candidates):
        return [], "abacus_unavailable", "Cannot rule out a matching ABACUS calculation without the parser"
    compatible = []
    for row in candidates:
        volume = cell_volume(row)
        if volume is None or volume <= 0:
            continue
        ratio = volume / primitive_volume
        if math.isfinite(ratio) and round(ratio) >= 1 and abs(ratio - round(ratio)) <= VOLUME_TOLERANCE * ratio:
            compatible.append(row)
    if not compatible:
        return [], "no_matching_calculation", "No calculation with a cell that is a multiple of the Phonopy primitive cell was found"
    successful_relaxations = [
        row
        for row in compatible
        if row.get("calc_type") == "optimise" and row.get("exit_status") == 0
    ]
    failed_relaxations = [
        row
        for row in candidates
        if row.get("calc_type") == "optimise" and row.get("exit_status") != 0
    ]
    if failed_relaxations and not successful_relaxations:
        return [], "failed_optimization", "The relaxation with a matching cell did not finish successfully"
    successful = [row for row in compatible if row.get("exit_status") == 0]
    if not successful:
        return [], "failed_calculation", "The calculations with a matching cell did not finish successfully"
    # A phonopy chain never mixes engines: when calculations of different
    # engines match the same primitive cell, the match is accidental
    engines = {row.get("engine") for row in compatible if row.get("engine")}
    if len(engines) > 1:
        return [], "ambiguous_engines", "Calculations of different engines match the Phonopy primitive cell"
    pool = [row for row in successful if row.get("calc_type") == "optimise"] or successful
    if len({(row.get("chemical_formula"), row.get("engine")) for row in pool}) > 1:
        return [], "ambiguous_candidates", "Different calculations match the Phonopy primitive cell"
    return sorted(pool, key=lambda row: (
        row.get("exit_status") == 0, row.get("calc_date") or "", str(row.get("output_path", ""))
    ), reverse=True), None, None


def find_calculation(candidates: list[dict], primitive_volume: float | None):
    """Return a tentative candidate when only the volume is available."""
    pool, _, message = _candidate_pool(candidates, primitive_volume)
    return (pool[0] if pool else None), message


def geometry_matches(row: dict, primitive_lattice: list | None) -> bool:
    """Whether the cell of a calculation has the same SHAPE as the Phonopy
    primitive cell: equal b/a and c/a ratios (1%) and angles (0.5 deg).
    A volume match alone is not a geometry match."""
    if not primitive_lattice:
        return False
    try:
        from ase.geometry import cell_to_cellpar

        prim = cell_to_cellpar(np.array(primitive_lattice, dtype=float))
        have = np.array([float(row[key]) for key in ("a", "b", "c", "alpha", "beta", "gamma")])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    if have[0] <= 0 or prim[0] <= 0:
        return False
    ratios_match = np.allclose(prim[1:3] / prim[0], have[1:3] / have[0], rtol=0.01)
    angles_match = np.allclose(prim[3:6], have[3:6], atol=0.5)
    return bool(ratios_match and angles_match)


def _primitive_structure(atoms: Atoms) -> Atoms | None:
    # Keep any residual distortion when reducing a conventional cell.
    cell = spglib.standardize_cell(
        (atoms.cell, atoms.get_scaled_positions(), atoms.numbers),
        to_primitive=True,
        no_idealize=True,
        symprec=SITE_TOLERANCE_ANGSTROM,
    )
    if cell is None:
        return None
    lattice, sites, numbers = cell
    return Atoms(numbers=numbers, scaled_positions=sites, cell=lattice, pbc=True)


def _compare_sites(reference: Atoms, relaxed: Atoms) -> str:
    """Match every original site, including every copy in a supercell."""
    copies, remainder = divmod(len(relaxed), len(reference))
    if remainder or not copies or not np.array_equal(
        np.sort(relaxed.numbers), np.repeat(np.sort(reference.numbers), copies)
    ):
        return "species_mismatch"
    # Express the full relaxed structure in its primitive basis. A reduction
    # alone could silently discard a distorted copy of a site.
    primitive = _primitive_structure(relaxed)
    if primitive is None:
        return "primitive_reduction_failed"
    if len(primitive) != len(reference):
        return "positions_mismatch"
    expected = reference.cell.cellpar()
    actual = primitive.cell.cellpar()
    if not np.allclose(expected[:3], actual[:3], rtol=LATTICE_LENGTH_RTOL, atol=0):
        return "lattice_mismatch"
    if not np.allclose(expected[3:], actual[3:], rtol=0, atol=LATTICE_ANGLE_ATOL_DEG):
        return "lattice_mismatch"

    positions = reference.get_scaled_positions() @ primitive.cell
    mismatch = reference.numbers[:, None] != relaxed.numbers
    for origin in primitive.positions[primitive.numbers == reference.numbers[0]]:
        translated = positions + origin - positions[0]
        _, distances = get_distances(translated, relaxed.positions, cell=primitive.cell, pbc=True)
        allowed = ~mismatch & (distances <= SITE_TOLERANCE_ANGSTROM)
        if not allowed.any(axis=0).all():
            continue
        if (allowed.sum(axis=0) == 1).all():
            if (allowed.sum(axis=1) == copies).all():
                return "matched"
            continue
        incompatible = ~np.repeat(allowed, copies, axis=0)
        rows, columns = linear_sum_assignment(incompatible)
        if not incompatible[rows, columns].any():
            return "matched"
    return "positions_mismatch"


_STRUCTURE_ERRORS = (KeyError, IndexError, TypeError, ValueError, RuntimeError, OverflowError,
                     FloatingPointError, np.linalg.LinAlgError, _SPGLIB_ERROR)


def _read_reference(path: Path, primitive_lattice: list):
    """Read and reduce the archived reference once per q-points file."""
    try:
        data = yaml.safe_load(path.with_name("phonopy.yaml").read_text(encoding="utf-8"))
        primitive = data["primitive_cell"]
        lattice = np.asarray(primitive["lattice"], dtype=float)
        if lattice.shape != (3, 3) or not np.isfinite(lattice).all():
            return None, "invalid_phonopy_yaml"
        if not np.allclose(lattice, primitive_lattice, atol=1e-5):
            return None, "lattice_mismatch"
        sites = primitive["points"]
        coords = np.asarray([site["coordinates"] for site in sites], dtype=float)
        if not sites or coords.shape != (len(sites), 3) or not np.isfinite(coords).all():
            return None, "invalid_phonopy_yaml"
        reference = Atoms(symbols=[site["symbol"] for site in sites],
                          scaled_positions=coords, cell=lattice, pbc=True)
        provenance = data.get("provenance", {})
        if not isinstance(provenance, dict):
            return None, "invalid_phonopy_yaml"
        for field in ("optimization_uuid", "engine", "pseudo_set", "basis_set"):
            if field in provenance and (not isinstance(provenance[field], str) or not provenance[field].strip()):
                return None, "invalid_phonopy_yaml"
        if "optimization_uuid" in provenance:
            provenance["optimization_uuid"] = str(UUID(str(provenance["optimization_uuid"])))
        reduced = _primitive_structure(reference)
        if reduced is not None:
            reduced.info["provenance"] = provenance
        return (reduced, None) if reduced is not None else (None, "primitive_reduction_failed")
    except FileNotFoundError:
        return None, "missing_phonopy_yaml"
    except (OSError, yaml.YAMLError, RecursionError, *_STRUCTURE_ERRORS):
        return None, "invalid_phonopy_yaml"


def _compare_candidate(reference: Atoms, row: dict) -> str:
    if any(row.get(key) is None for key in ("cell", "positions", "numbers")):
        return "missing_relaxed_structure"
    try:
        if np.shape(row["cell"]) != (3, 3) or np.shape(row["positions"]) != (len(row["numbers"]), 3):
            return "invalid_relaxed_structure"
        relaxed = Atoms(numbers=row["numbers"], positions=row["positions"], cell=row["cell"], pbc=True)
        if (not len(relaxed) or not np.isfinite(relaxed.positions).all()
                or not np.isfinite(relaxed.cell.array).all() or not math.isfinite(relaxed.get_volume()) or relaxed.get_volume() <= 0):
            return "invalid_relaxed_structure"
        return _compare_sites(reference, relaxed)
    except _STRUCTURE_ERRORS:
        return "primitive_reduction_failed"


def _select_optimization(path: Path, pool: list[dict], lattice: list):
    fallback = pool[0]
    if fallback.get("calc_type") != "optimise":
        return fallback, "no_optimization"
    reference, reason = _read_reference(path, lattice)
    if reference is None:
        return fallback, reason
    checked = [(candidate, _compare_candidate(reference, candidate))
               for candidate in pool if candidate.get("exit_status") == 0]
    matches = [candidate for candidate, result in checked if result == "matched"]
    provenance = reference.info["provenance"]
    constraints = {
        key: provenance[field]
        for field, key in (("optimization_uuid", "uuid"), ("engine", "engine"),
                           ("pseudo_set", "pseudo_set"), ("basis_set", "basis_set"))
        if provenance.get(field)
    }
    if matches and constraints:
        compatible = []
        missing_metadata = False
        for candidate in matches:
            metadata = dict(candidate)
            if "uuid" in constraints:
                try:
                    metadata["uuid"] = str(UUID(str(candidate.get("uuid"))))
                except ValueError:
                    metadata["uuid"] = None
            if any(metadata.get(k) is not None and metadata[k] != v for k, v in constraints.items()):
                continue
            if any(metadata.get(k) is None for k in constraints):
                missing_metadata = True
                continue
            compatible.append(candidate)
        if not compatible:
            return None, "unverified_provenance" if missing_metadata else "provenance_mismatch"
        matches = compatible
    if len(matches) > 1:
        return None, "ambiguous_candidates"
    if matches:
        return matches[0], "matched_provenance" if "uuid" in constraints else "matched"
    return fallback, checked[0][1]


def qpoints_summary(path: Path, candidates: list[dict]) -> dict:
    """Build the summary row of a ``qpoints.yaml`` file, identified by a calculation when possible."""
    row = {
        "source": "phonopy",
        "calc_type": "phonon",
        "output_path": str(path),
        "calc_date": datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        "has_phonons": False,
        "link_reason": "invalid_qpoints",
        "structure_matched": None,
        "provenance_confirmed": None,
        "provenance_status": "unverified",
        "exit_status": 1,
    }
    try:
        parsed = parse_qpoints(path)
    except IncompleteQpointsError as exc:
        row["exit_message"] = str(exc)
        return row
    if parsed is None:
        row["exit_message"] = "The q-point frequencies could not be read"
        return row
    row["exit_status"] = 0
    pool, reason, message = _candidate_pool(candidates, parsed["primitive_volume"])
    if pool:
        calculation, reason = _select_optimization(path, pool, parsed["primitive_lattice"])
        if calculation is None:
            message = {
                "unverified_provenance": "Missing metadata for the archived optimization",
                "provenance_mismatch": "Archived metadata conflicts with the matching optimizations",
                "ambiguous_candidates": "Multiple successful optimizations match the archived structure",
            }[reason]
    else:
        calculation = None
    row["link_reason"] = reason
    matched = reason in ("matched", "matched_provenance")
    if matched or reason in ("unverified_provenance", "provenance_mismatch"):
        row["structure_matched"] = True
    elif reason in ("positions_mismatch", "lattice_mismatch", "species_mismatch"):
        row["structure_matched"] = False
    # Even a UUID match cannot establish the settings of every force run.
    if matched:
        row["provenance_status"] = "partial"
    elif row["structure_matched"] is False or reason == "provenance_mismatch":
        row["provenance_status"] = "mismatch"
    if reason == "matched_provenance":
        row["provenance_confirmed"] = True
    elif reason in ("unverified_provenance", "provenance_mismatch"):
        row["provenance_confirmed"] = False
    if calculation is None:
        row["exit_message"] = message
    row.update({key: parsed[key] for key in parsed if key not in ("details", "primitive_lattice")})
    for key in ("engine", "chemical_formula"):
        row[key] = calculation.get(key) if calculation else None
    row["linked_output_path"] = calculation["output_path"] if calculation else None
    if calculation is None:
        row["geometry_matched"] = None
        row["optimise_link_confirmed"] = None
    else:
        row["geometry_matched"] = geometry_matches(calculation, parsed["primitive_lattice"])
        row["optimise_link_confirmed"] = matched
    if calculation is not None:
        row["details"] = parsed["details"]
    return row


def append_details(row: dict, phonon_store: list[dict]) -> None:
    """Add the frequency of every mode of an identified q-points row to the phonon table."""
    for detail in row["details"]:
        phonon_store.append({
            "uuid": row.get("uuid"),
            "engine": row["engine"],
            "chemical_formula": row["chemical_formula"],
            "output_path": row["output_path"],
            "source_file": row.get("source_file"),
            "q_point": detail["q_point"],
            "branch_index": detail["branch_index"],
            "frequency_thz": detail["frequency_thz"],
            "is_imaginary": detail["is_imaginary"],
            "temperature_k": None,
            "modes_count": row["phonon_modes_count"],
        })
