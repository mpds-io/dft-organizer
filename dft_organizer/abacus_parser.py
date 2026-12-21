"""Read ABACUS calculation results from files without loading an AiiDA profile.

The parsing of logs and structure files is done by the pure-Python parsers of
``aiida_abacus``; this module only locates the files and converts the results
into the fields of the summary.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

from ase import Atoms

from dft_organizer.ase_utils import get_formula
from dft_organizer.structures import composition_n_atoms, get_space_group_robust

LOG_NAME = re.compile(r"running_(scf|relax|cell-relax)\.log")
BANNER = re.compile(r"^[ \t]*ABACUS v[^\n]*$", re.MULTILINE)
DEFAULT_STRU = "STRU"


class AbacusUnavailableError(ImportError):
    """The optional ABACUS parser is missing or incompatible."""


def require_abacus():
    try:
        from aiida_abacus.parsers import raw_parsers
    except ImportError as exc:
        raise AbacusUnavailableError(
            "ABACUS file reports require Python 3.10+ and aiida-penteract 0.3.3. Install with pip install '.[abacus]'."
        ) from exc
    required = ("AbacusRawParser", "InternalParametersParser", "StruParser", "order_stru_candidates")
    if not all(hasattr(raw_parsers, name) for name in required):
        raise AbacusUnavailableError(
            "Incompatible ABACUS parser. Install aiida-penteract 0.3.3 with pip install '.[abacus]'."
        )
    return raw_parsers


def find_abacus_log(directory: Path, filenames: list[str]) -> Path | None:
    """Return the ABACUS log in ``directory``, recognized by its version banner."""
    for name in sorted(filenames):
        if LOG_NAME.fullmatch(name):
            path = directory / name
            if path.is_file():
                with path.open(encoding="utf-8", errors="replace") as stream:
                    if BANNER.search(stream.read(6000)):
                        return path
    return None


def read_structure(path: Path) -> Atoms:
    cell, positions, species = require_abacus().StruParser(path).parse()
    return Atoms(symbols=species, cell=cell, positions=positions, pbc=True)


def structure_fields(atoms: Atoms) -> dict:
    parameters = dict(
        zip(("a", "b", "c", "alpha", "beta", "gamma"), atoms.cell.cellpar().tolist())
    )
    formula = get_formula(atoms)
    return {
        **parameters,
        "chemical_formula": formula,
        "composition_n_atoms": composition_n_atoms(formula, len(atoms)),
        "cell": atoms.cell.array.tolist(),
        "positions": atoms.positions.tolist(),
        "numbers": atoms.numbers.tolist(),
        "space_group": get_space_group_robust(
            atoms.cell, atoms.get_scaled_positions(), atoms.numbers
        ),
    }


def parse_abacus_log(text: str, mode: str) -> dict:
    """Summarize one ABACUS ``running_*.log``; ``mode`` is the calculation type."""
    results = require_abacus().AbacusRawParser(io.StringIO(text)).parse()
    try:
        energy = float(results["total_energy"]) if results.get("total_energy") else None
    except ValueError:
        energy = None
    scf_converged = results.get("scf_converged")
    relaxation_converged = results.get("relaxation_converged")
    result = {
        "calc_type": "scf" if mode == "scf" else "optimise",
        "scf_iterations_total": results.get("scf_iterations_total"),
        "ionic_steps": results.get("ionic_steps"),
        "scf_iterations_last": results.get("scf_iterations_last"),
        "scf_converged": scf_converged,
        "relaxation_converged": relaxation_converged if mode != "scf" else None,
        "exit_status": 0
        if energy is not None
        and scf_converged
        and (mode == "scf" or relaxation_converged)
        else 1,
        "total_energy": energy,
        "fermi_energy": results.get("fermi_level"),
        "bandgap": results.get("bandgap"),
        "bandgap_up": results.get("bandgap_up"),
        "bandgap_dw": results.get("bandgap_dw"),
    }
    for key in ("final_forces", "final_stress", "force_unit", "stress_unit"):
        result[key] = results.get(key)
    seconds = results.get("wall_time_seconds")
    result["duration"] = seconds / 3600 if seconds is not None else None
    if result["exit_status"]:
        if energy is None:
            result["exit_message"] = "Calculation did not finish: no final energy"
        elif scf_converged is not True:
            result["exit_message"] = "Electronic SCF convergence was not reached"
        else:
            result["exit_message"] = "Geometry relaxation did not converge"
    return result


def _input_stru_file(directories: list[Path]) -> str:
    """Structure file name set by ``stru_file`` in the ABACUS ``INPUT``."""
    for directory in directories:
        path = directory / "INPUT"
        if not path.is_file():
            continue
        try:
            return Path(
                require_abacus().InternalParametersParser(path).parse().get("stru_file") or DEFAULT_STRU
            ).name
        except (OSError, ValueError, IndexError):
            break
    return DEFAULT_STRU


def _find_structure(directories: list[Path], mode: str) -> Path | None:
    """Locate the structure of the calculation: the input for SCF, the final one otherwise."""
    if mode == "scf":
        names = [_input_stru_file(directories), DEFAULT_STRU, "STRU_FINAL"]
    else:
        names = require_abacus().order_stru_candidates(
            sorted(
                path.name
                for directory in directories
                if directory.is_dir()
                for path in directory.iterdir()
            )
        )
    for name in names:
        for directory in directories:
            path = directory / name
            if path.is_file() and path.stat().st_size > 0:
                return path
    return None


def parse_abacus_output(path: Path) -> dict:
    """Summarize the calculation whose log is ``path``, including its structure."""
    mode = LOG_NAME.fullmatch(path.name)[1]
    result = parse_abacus_log(path.read_text(encoding="utf-8", errors="replace"), mode)
    directories = [path.parent]
    if path.parent.name.startswith("OUT."):
        directories.append(path.parent.parent)
    else:
        directories += [d for d in sorted(path.parent.glob("OUT.*")) if d.is_dir()]
    structure = _find_structure(directories, mode)
    if structure is None:
        result["structure_error"] = f"No structure file found next to {path.name}"
    else:
        try:
            result.update(structure_fields(read_structure(structure)))
        except (OSError, ValueError, KeyError, IndexError) as exc:
            result["structure_error"] = f"{structure.name}: {exc}"
    return result
