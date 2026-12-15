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

import numpy as np
import spglib
import yaml
from ase import Atoms
from ase.geometry import get_distances
from scipy.optimize import linear_sum_assignment

from dft_organizer.crystal_parser.properties.phonon import IMAG_THRESHOLD_THZ

# Relative tolerance for the ratio between a cell volume and the primitive cell volume
VOLUME_TOLERANCE = 0.01


def parse_qpoints(path: Path) -> dict | None:
    """Summarize a Phonopy ``qpoints.yaml``; returns None when it cannot be read."""
    try:
        data = yaml.safe_load(Path(path).read_text())
        points = data["phonon"]
        reciprocal = np.array(data["reciprocal_lattice"], dtype=float)
        details = []
        frequencies = []
        for point in points:
            position = point["q-position"]
            if len(position) != 3:
                return None
            q_point = [float(value) for value in position]
            for branch, band in enumerate(point["band"], start=1):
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
    except (OSError, ValueError, KeyError, TypeError, IndexError, yaml.YAMLError):
        return None
    if not frequencies or reciprocal.shape != (3, 3):
        return None
    values = np.array(frequencies)
    determinant = abs(np.linalg.det(reciprocal))
    primitive_lattice = None
    if determinant > 0:
        # Real-space primitive cell of the Phonopy run, up to orientation
        primitive_lattice = np.linalg.inv(reciprocal).T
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
        "primitive_volume": 1.0 / determinant if determinant > 0 else None,
        "primitive_lattice": primitive_lattice.tolist() if primitive_lattice is not None else None,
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
    except (KeyError, TypeError, ValueError):
        return None
    cosines = [math.cos(math.radians(angle)) for angle in (alpha, beta, gamma)]
    ca, cb, cg = cosines
    radicand = 1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg
    return a * b * c * math.sqrt(radicand) if radicand > 0 else None


def find_calculation(candidates: list[dict], primitive_volume: float | None):
    """
    Return a calculation the q-points belong to, and why none was chosen.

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
    if primitive_volume is None:
        return None, "The primitive cell of qpoints.yaml could not be read"
    compatible = []
    for row in candidates:
        volume = cell_volume(row)
        if volume is None or volume <= 0:
            continue
        ratio = volume / primitive_volume
        if round(ratio) >= 1 and abs(ratio - round(ratio)) <= VOLUME_TOLERANCE * ratio:
            compatible.append(row)
    if not compatible:
        return None, "No calculation with a cell that is a multiple of the Phonopy primitive cell was found"
    successful_relaxations = [
        row
        for row in compatible
        if row.get("calc_type") == "optimise" and row.get("exit_status") == 0
    ]
    failed_relaxations = [
        row
        for row in candidates
        if row.get("calc_type") == "optimise" and row.get("exit_status") not in (None, 0)
    ]
    if failed_relaxations and not successful_relaxations:
        return None, "The relaxation with a matching cell did not finish successfully"
    successful = [row for row in compatible if row.get("exit_status") in (None, 0)]
    if not successful:
        return None, "The calculations with a matching cell did not finish successfully"
    # A phonopy chain never mixes engines: when calculations of different
    # engines match the same primitive cell, the match is accidental
    engines = {row.get("engine") for row in compatible if row.get("engine")}
    if len(engines) > 1:
        return None, "Calculations of different engines match the Phonopy primitive cell"
    pool = [row for row in successful if row.get("calc_type") == "optimise"] or successful
    if len({(row.get("chemical_formula"), row.get("engine")) for row in pool}) > 1:
        return None, "Different calculations match the Phonopy primitive cell"
    return max(pool, key=lambda row: (row.get("exit_status") == 0, row.get("calc_date") or "")), None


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
    except (KeyError, TypeError, ValueError):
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
    )
    if cell is None:
        return None
    lattice, sites, numbers = cell
    return Atoms(numbers=numbers, scaled_positions=sites, cell=lattice, pbc=True)


def _same_primitive_structure(reference: Atoms, relaxed: Atoms) -> bool:
    """Compare sites in the same primitive basis, allowing a common origin shift."""
    if not np.array_equal(np.sort(reference.numbers), np.sort(relaxed.numbers)):
        return False
    expected = reference.cell.cellpar()
    actual = relaxed.cell.cellpar()
    if not np.allclose(expected[:3], actual[:3], rtol=0.001, atol=0):
        return False
    if not np.allclose(expected[3:], actual[3:], rtol=0, atol=0.1):
        return False

    reference_positions = reference.get_scaled_positions() @ relaxed.cell
    species_mismatch = reference.numbers[:, None] != relaxed.numbers
    for origin in relaxed.positions[~species_mismatch[0]]:
        translated = reference_positions + origin - reference_positions[0]
        _, distances = get_distances(translated, relaxed.positions, cell=relaxed.cell, pbc=True)
        incompatible = species_mismatch | ~(distances <= 0.005)
        rows, columns = linear_sum_assignment(incompatible)
        if not incompatible[rows, columns].any():
            return True
    return False


def _relaxed_structure_matches(
    qpoints_path: Path, calculation: dict, primitive_lattice: list | None
) -> bool:
    """Verify the optimized structure against the archived Phonopy primitive."""
    if primitive_lattice is None or any(
        calculation.get(key) is None for key in ("cell", "positions", "numbers")
    ):
        return False
    try:
        structure_file = qpoints_path.with_name("phonopy.yaml")
        primitive = yaml.safe_load(structure_file.read_text(encoding="utf-8"))["primitive_cell"]
        lattice = np.asarray(primitive["lattice"], dtype=float)
        if lattice.shape != (3, 3) or not np.allclose(lattice, primitive_lattice, atol=1e-5):
            return False
        sites = primitive["points"]
        reference = Atoms(
            symbols=[site["symbol"] for site in sites],
            scaled_positions=[site["coordinates"] for site in sites],
            cell=lattice,
            pbc=True,
        )
        relaxed = Atoms(
            numbers=calculation["numbers"],
            positions=calculation["positions"],
            cell=calculation["cell"],
            pbc=True,
        )
        if not len(reference) or not len(relaxed):
            return False
        reference = _primitive_structure(reference)
        relaxed = _primitive_structure(relaxed)
        if reference is None or relaxed is None:
            return False
        return _same_primitive_structure(reference, relaxed)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, yaml.YAMLError):
        return False


def qpoints_summary(path: Path, candidates: list[dict]) -> dict:
    """Build the summary row of a ``qpoints.yaml`` file, identified by a calculation when possible."""
    row = {
        "source": "phonopy",
        "calc_type": "phonon",
        "output_path": str(path),
        "calc_date": datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        "has_phonons": False,
        "exit_status": 1,
    }
    parsed = parse_qpoints(path)
    if parsed is None:
        row["exit_message"] = "The q-point frequencies could not be read"
        return row
    row["exit_status"] = 0
    calculation, message = find_calculation(candidates, parsed["primitive_volume"])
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
        row["optimise_link_confirmed"] = bool(
            calculation.get("calc_type") == "optimise"
            and calculation.get("exit_status") == 0
            and _relaxed_structure_matches(path, calculation, parsed["primitive_lattice"])
        )
    if calculation is not None:
        row["details"] = parsed["details"]
    return row


def append_details(row: dict, phonon_store: list[dict]) -> None:
    """Add the frequency of every mode of an identified q-points row to the phonon table."""
    for detail in row["details"]:
        phonon_store.append({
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
