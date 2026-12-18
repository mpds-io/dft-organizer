"""Reconstruct a Phonopy mesh from local files without loading an AiiDA profile."""

from datetime import datetime
from inspect import signature
from pathlib import Path
from uuid import UUID

import numpy as np
import yaml
from ase import Atoms
from ase.data import atomic_masses, atomic_numbers, chemical_symbols

from .ase_utils import get_formula
from .phonon_utils import (
    DEFAULT_MESH,
    PHONON_SYMPREC,
    compute_pearson_symbol,
    DEFAULT_THRESHOLD_CM1,
    VaspToCm,
    extract_gamma_freqs,
)


def structure_candidates(rows):
    """Use actual input species, not the anonymized Phonopy labels."""
    from ase.io import read

    candidates = []
    for row in rows:
        try:
            if row["engine"] == "fleur":
                path = Path(row["output_path"]).with_name("inp.xml")
                if not path.is_file():
                    continue
                atoms = read(path, format="fleur-xml")
            elif row["engine"] == "abacus" and row.get("numbers"):
                path = Path(row["output_path"])
                atoms = Atoms(
                    numbers=row["numbers"],
                    cell=row["cell"],
                    positions=row["positions"],
                    pbc=True,
                )
            else:
                continue
        except Exception:
            # An unreadable input cannot substantiate the species assignment.
            continue
        candidates.append((row["engine"], atoms, str(path)))
    return candidates


def _match_structure(supercell, candidates):
    """Allow a single finite displacement, requiring a unique site mapping."""
    from ase.geometry import get_distances

    matches = set()
    for engine, atoms, path in candidates:
        if len(atoms) != len(supercell) or not np.allclose(
            atoms.cell.array, supercell.cell, rtol=1e-5, atol=1e-5
        ):
            continue
        _, distances = get_distances(
            supercell.positions, atoms.positions, cell=supercell.cell, pbc=True
        )
        near = distances <= 0.05
        if not (np.all(near.sum(axis=0) == 1) and np.all(near.sum(axis=1) == 1)):
            continue
        if np.count_nonzero(distances.min(axis=1) > 0.002) > 1:
            continue
        ordered = atoms[near.argmax(axis=1)]
        if not np.allclose(ordered.get_masses(), supercell.masses, atol=0.02, rtol=0):
            continue
        matches.add((engine, get_formula(ordered)))
    return matches


def _identity(unit, supercell, candidates):
    symbols = unit.symbols
    unique = list(dict.fromkeys(symbols))
    placeholder = unique == chemical_symbols[1 : len(unique) + 1] and all(
        abs(atomic_masses[atomic_numbers[s]] - m) > 2
        for s, m in zip(symbols, unit.masses)
    )
    matches = _match_structure(supercell, candidates)
    formulas = {formula for _, formula in matches}
    if placeholder:
        if len(formulas) != 1:
            raise ValueError(
                "Placeholder species require a matching DFT input structure"
            )
        formula = formulas.pop()
        source = "matched_dft_structure"
    else:
        formula = get_formula(Atoms(symbols))
        source = "symbols"
    engines = {engine for engine, candidate in matches if candidate == formula}
    return formula, source, next(iter(engines)) if len(engines) == 1 else None


def _thermal_properties(freqs, temperature=300):
    """Match the custom WorkChain integration at one temperature.

    Each irreducible point has equal weight. The custom convention uses
    absolute frequencies and omits exactly zero modes.
    """
    from phonopy.units import EvTokJmol, Kb, THzToEv

    energy = np.abs(freqs[freqs != 0]) * (THzToEv / 33.3564)
    x = energy / (Kb * temperature)
    occupation = np.exp(-x)
    denominator = -np.expm1(-x)
    log_term = np.log(denominator)
    factor = EvTokJmol / len(freqs)
    zpe = factor * energy.sum() / 2
    return {
        "t_eval": temperature,
        "zpe_kjmol": zpe,
        "f_at_t_kjmol": zpe + factor * Kb * temperature * log_term.sum(),
        "s_at_t_jkmol": 1000
        * factor
        * Kb
        * (x * occupation / denominator - log_term).sum(),
        "cv_at_t_jkmol": 1000
        * factor
        * Kb
        * ((x / denominator) ** 2 * occupation).sum(),
    }


def _mesh(path, candidates=()):
    import spglib
    import h5py
    from phonopy import Phonopy
    from phonopy.harmonic.force_constants import compact_fc_to_full_fc
    from phonopy.structure.atoms import PhonopyAtoms

    data = yaml.safe_load(path.with_name("phonopy.yaml").read_text())
    cell = data["unit_cell"]
    sites = cell["points"]
    unit = PhonopyAtoms(
        symbols=[s["symbol"] for s in sites],
        masses=[s["mass"] for s in sites],
        scaled_positions=[s["coordinates"] for s in sites],
        cell=cell["lattice"],
    )
    matrix = np.asarray(data["supercell_matrix"])
    if matrix.shape != (3, 3) or matrix.dtype.kind not in "iu":
        raise ValueError("Invalid supercell matrix")
    size = int(round(np.linalg.det(matrix))) * len(unit)
    if size <= 0 or not np.isfinite(unit.masses).all() or np.any(unit.masses <= 0):
        raise ValueError("Invalid cell size or atomic masses")
    if (
        not np.isfinite(unit.cell).all()
        or not np.isfinite(unit.positions).all()
        or abs(np.linalg.det(unit.cell)) < 1e-12
    ):
        raise ValueError("Invalid unit cell")
    with h5py.File(path, "r") as h:
        units = data.get("physical_unit", {})
        if units.get("length", "angstrom") != "angstrom":
            raise ValueError("Expected Cartesian lengths in angstrom")
        fc_units = [units.get("force_constants")]
        if "physical_unit" in h:
            unit_name = np.asarray(h["physical_unit"]).item()
            fc_units.append(
                unit_name.decode() if isinstance(unit_name, bytes) else unit_name
            )
        if not any(fc_units) or any(u and u != "eV/angstrom^2" for u in fc_units):
            raise ValueError("Expected force constants in eV/angstrom^2")
        dataset = h["force_constants"]
        if (
            dataset.shape[1:] != (size, 3, 3)
            or dataset.dtype.kind != "f"
            or not 0 < dataset.shape[0] <= size
        ):
            raise ValueError("Force constants do not match the supercell")
        fc = np.asarray(dataset, dtype="double")
        if not np.isfinite(fc).all():
            raise ValueError("Non-finite force constants")
        if len(fc) != size:
            archive = Phonopy(
                unit, matrix, primitive_matrix=data.get("primitive_matrix")
            )
            mapping = archive.primitive.p2s_map
            if len(fc) != len(mapping) or not np.array_equal(h["p2s_map"][:], mapping):
                raise ValueError(
                    "Compact force constants disagree with the primitive mapping"
                )
            # Phonopy 2.19 takes Phonopy, newer versions take Primitive.
            args = signature(compact_fc_to_full_fc).parameters
            target = archive.primitive if "primitive" in args else archive
            fc = compact_fc_to_full_fc(target, fc)

    # Keep the exported site representatives: wrapping only the coordinates
    # without permuting force-constant indices changes the dynamical matrix.
    ph = Phonopy(unit, matrix, factor=VaspToCm)
    ph.force_constants = fc
    ph.symmetrize_force_constants()
    ph.run_mesh(DEFAULT_MESH)
    mesh = ph.get_mesh_dict()
    freqs, points = mesh["frequencies"], mesh["qpoints"]
    ph.run_qpoints([[0, 0, 0]])
    gamma = ph.get_qpoints_dict()["frequencies"][0]
    if (
        not len(points)
        or freqs.shape != (len(points), 3 * len(unit))
        or len(gamma) != 3 * len(unit)
        or not np.isfinite(freqs).all()
        or not np.isfinite(gamma).all()
        or not np.isfinite(points).all()
    ):
        raise ValueError("Invalid Phonopy frequencies")
    formula, source, engine = _identity(unit, ph.supercell, candidates)
    symmetry = spglib.get_symmetry_dataset(
        (unit.cell, unit.scaled_positions, unit.numbers), symprec=PHONON_SYMPREC
    )
    from ase.geometry import cell_to_cellpar

    cell_fields = dict(
        zip(
            ("a", "b", "c", "alpha", "beta", "gamma"),
            cell_to_cellpar(unit.cell).round(6).tolist(),
        )
    )
    optical = extract_gamma_freqs(freqs, gamma_freqs_cm1=gamma)
    thz = freqs / 33.3564
    imaginary = freqs < DEFAULT_THRESHOLD_CM1
    details = [
        dict(
            q_point=point.tolist(),
            branch_index=j + 1,
            frequency_thz=float(value),
            is_imaginary=bool(imaginary[i, j]),
        )
        for i, point in enumerate(points)
        for j, value in enumerate(thz[i])
    ]
    return {
        "chemical_formula": formula,
        "formula_source": source,
        "engine": engine,
        "engine_source": "matched_dft_structure" if engine else None,
        "space_group": symmetry.number
        if symmetry
        else data.get("space_group", {}).get("number"),
        "space_group_symprec": PHONON_SYMPREC if symmetry else None,
        "yaml_space_group": data.get("space_group", {}).get("number"),
        "pearson": compute_pearson_symbol(
            unit.cell, unit.scaled_positions, unit.numbers
        ),
        **cell_fields,
        "n_qpoints": len(points),
        "n_bands": len(gamma),
        "n_imaginary": int(imaginary.sum()),
        "gamma_n_optical": len(optical),
        **{f"gamma_opt_{i + 1}_cm1": round(v, 2) for i, v in enumerate(optical[:12])},
        **_thermal_properties(freqs),
        "phonon_modes_count": len(gamma),
        "phonon_n_imag": int(imaginary.sum()),
        "phonon_freq_min": float(thz.min()),
        "phonon_freq_max": float(thz.max()),
        "phonon_freq_mean": float(thz.mean()),
        "phonon_freq_std": float(thz.std()),
        "details": details,
    }


def force_constants_summary(path: Path, candidates=()) -> dict:
    row = {
        "engine": None,
        "source": "phonopy",
        "calc_type": "phonon",
        "output_path": str(path),
        "source_file": str(path),
        "calc_date": datetime.fromtimestamp(path.stat().st_mtime).strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "provenance_status": "unverified",
        "has_phonons": False,
        "exit_status": 1,
    }
    try:
        row["uuid"] = str(UUID("".join(path.parent.parts[-3:])))
    except ValueError:
        pass
    try:
        row.update(_mesh(path, candidates))
    except ImportError as exc:
        row["exit_message"] = (
            f"Install the phonopy extra with pip install '.[phonopy]' ({exc})"
        )
    except Exception as exc:
        # Phonopy and h5py raise several format-specific exception types.
        row["exit_message"] = f"Cannot read Phonopy force constants: {exc}"
    else:
        row.update(has_phonons=True, exit_status=0)
    return row
