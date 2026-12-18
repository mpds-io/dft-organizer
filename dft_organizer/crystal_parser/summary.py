from __future__ import annotations

from pathlib import Path
import math
import re

import numpy as np
from pycrystal import CRYSTOUT, CRYSTOUT_Error
from ase.geometry import cell_to_cellpar

from dft_organizer.ase_utils import get_formula
from .spectra import side_properties
from .transport import TRANSPORT_FILES as _TRANSPORT_FILES, transport_summary
from dft_organizer.crystal_parser.properties.phonon import parse_crystal_phonons

def refine_crystal_properties_type(
    calc_dir: Path, output_path: Path, allow_side_files: bool = True
) -> str:
    """Refine a CRYSTAL ``properties`` calc_type into a specific subtype.

    Detection order (first match wins):
    1. ``SEEBECK.DAT`` / ``SIGMA.DAT`` / ``KAPPA.DAT`` / ``TDF.DAT`` present -> ``transport``
    2. ``PHONON.DAT`` / ``FREQ.DAT`` present, or ``FREQCALC`` / ``FREQUENCY CALCULATION``
       in the OUTPUT text -> ``phonon``
    3. ``ELASTIC.DAT`` present, or ``ELASTIC`` in the OUTPUT text -> ``elastic``
    4. ``BAND.DAT`` / ``DOSS.DAT`` present -> ``electron``
    5. otherwise ``properties`` (unchanged)

    Side files are the stage products of the properties run of the directory.
    When the directory also holds an ``OUTPUT_prop`` (a separate properties
    stage), they belong to that stage and must not refine an SCF OUTPUT.
    """
    if allow_side_files:
        try:
            names = set(p.name.upper() for p in calc_dir.iterdir() if p.is_file())
        except Exception:
            names = set()
        if names & _TRANSPORT_FILES:
            return "transport"
        if {"PHONON.DAT", "FREQ.DAT"} & names:
            return "phonon"
        if "ELASTIC.DAT" in names:
            return "elastic"
        if {"BAND.DAT", "DOSS.DAT", "FORT.25"} & names:
            return "electron"

    try:
        text = output_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return "properties"
    if "FREQCALC" in text or "FREQUENCY CALCULATION" in text:
        return "phonon"
    if "ELASTIC" in text:
        return "elastic"
    return "properties"


def count_optimization_cycles(filename):
    """
    Count the number of geometry optimization cycles in CRYSTAL output files.
    Looks for lines containing "OPTIMIZATION - POINT N".
    """
    with open(filename, 'r') as f:
        content = f.read()

    # Pattern matches "COORDINATE AND CELL OPTIMIZATION - POINT N" where N is a number
    pattern = r'OPTIMIZATION - POINT\s+(\d+)'
    matches = re.findall(pattern, content)

    if matches:
        num_cycles = len(matches)
        print(f"Number of geometry optimization cycles: {num_cycles}")
        print(f"Found points: {', '.join(matches)}")
        return num_cycles
    else:
        print("No optimization cycles found")
        return 0


def round_floats(obj, ndigits: int = 2):
    """Recursively round all numeric values in dict/list/tuple to ndigits."""
    if isinstance(obj, dict):
        return {k: round_floats(v, ndigits) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        t = [round_floats(v, ndigits) for v in obj]
        return t if isinstance(obj, list) else tuple(t)

    # numpy scalars -> python scalars
    if isinstance(obj, np.generic):
        obj = obj.item()

    # bool is subclass of int -> exclude it
    if isinstance(obj, bool):
        return obj

    if isinstance(obj, (int, float)):
        if isinstance(obj, float) and not math.isfinite(obj):
            return obj  # keep nan/inf as-is
        return round(obj, ndigits)

    return obj


_HARTREE_TO_EV = 27.2114

_FERMI_LINE = re.compile(r"FERMI ENERGY:\s*([-+0-9.Ee]+)\s*Ha")

_SCFLINE = re.compile(r" == SCF ENDED - ([^\n]+)")

_FORCES_BLOCK = re.compile(
    r"CARTESIAN FORCES IN HARTREE/BOHR[^\n]*\n(.*?)\n\s*RESULTANT FORCE",
    re.DOTALL,
)
_FORCE_LINE = re.compile(
    r"^\s*\d+\s+\d+\s+([-+\d.Ee]+)\s+([-+\d.Ee]+)\s+([-+\d.Ee]+)\s*$",
    re.MULTILINE,
)

_PROPS_TIMING = re.compile(r"TOTAL CPU TIME\s*=")


def _fermi_energy_from_text(text: str) -> float | None:
    """Fermi energy in eV from the last ``FERMI ENERGY: ... Ha`` line, if any."""
    matches = _FERMI_LINE.findall(text)
    if not matches:
        return None
    try:
        return round(float(matches[-1]) * _HARTREE_TO_EV, 6)
    except ValueError:
        return None


def _last_scf_converged(text: str) -> bool | None:
    """Convergence of the LAST ``SCF ENDED`` block, so an early converged step
    cannot mask a later failure. ``None`` when the output has no SCF end."""
    matches = _SCFLINE.findall(text)
    if not matches:
        return None
    return matches[-1].strip().upper().startswith("CONVERGENCE ON ENERGY")


def _forces_from_text(text: str) -> list[list[float]] | None:
    """Forces of the last ``CARTESIAN FORCES IN HARTREE/BOHR`` block, in
    Hartree/Bohr. CRYSTAL prints one line per atom of the cell."""
    blocks = _FORCES_BLOCK.findall(text)
    if not blocks:
        return None
    forces = [
        [float(m.group(1)), float(m.group(2)), float(m.group(3))]
        for m in _FORCE_LINE.finditer(blocks[-1])
    ]
    return forces or None


def _crystal_result_ready(
    output_path: Path,
    subtype: str,
    optgeom: bool,
    ion_converged,
    energy,
    text: str,
    prop_stage: bool = False,
    allow_side_files: bool = True,
    phonon_cache: dict | None = None,
    transport: dict | None = None,
    spectra: dict | None = None,
) -> tuple[bool | None, str]:
    """Whether the required result of the run is present, and why it is not.

    ``prop_stage`` marks the properties stage (``OUTPUT_prop`` or a
    properties-only OUTPUT): the SCF energy is not its result, and a generic
    properties run without side files has no defined result to confirm.
    """
    if optgeom:
        return ion_converged is True, "Geometry relaxation did not converge"
    if subtype == "transport":
        return bool(transport and transport.get("transport_details")), "No valid CRYSTAL transport data"
    if subtype == "electron":
        present = bool({"fort.25", "BAND.DAT", "DOSS.DAT"} & (spectra or {}).keys())
        return present, "No band data (BAND.DAT/DOSS.DAT)"
    if subtype == "elastic":
        present = "ELASTIC.DAT" in (spectra or {})
        return present, "No elastic constants data (ELASTIC.DAT)"
    if subtype == "phonon":
        parsed = parse_crystal_phonons(
            output_path, text=text, allow_side_files=allow_side_files
        )
        if phonon_cache is not None:
            phonon_cache[output_path] = parsed
        return parsed is not None, "Frequency calculation produced no frequency block"
    if prop_stage:
        return None, "No result file of a generic properties run"
    return energy is not None, "Calculation did not finish: no final energy"


def _set_exit_status(results: dict, program_finished, scf_converged, result_ready, result_message) -> None:
    """exit_status derived from the files: 0 when the files confirm the
    completion of the required stages, 1 on a confirmed error or interruption,
    None (with the reason in exit_message) when a state cannot be determined."""
    failures = []
    if result_ready is False:
        failures.append(result_message)
    if scf_converged is False:
        failures.append("Electronic SCF convergence was not reached")
    if program_finished is False:
        failures.append("CRYSTAL did not finish normally")
    if failures:
        results["exit_status"] = 1
        results["exit_message"] = failures[0]
        return
    if program_finished is True and result_ready is True:
        results["exit_status"] = 0
        return
    unknown = []
    if program_finished is None:
        unknown.append("program completion")
    if result_ready is None:
        unknown.append("requested result")
    results["exit_status"] = None
    results["exit_message"] = "Could not determine: " + ", ".join(unknown)


def _structure_displacement(structures: list) -> dict:
    if not structures or len(structures) < 2:
        return {"sum_sq_disp": float("nan"), "rmsd_disp": float("nan")}

    first = structures[0]
    last = structures[-1]

    pos_init = np.array(first.positions, dtype=float)
    pos_final = np.array(last.positions, dtype=float)

    if pos_init.shape != pos_final.shape:
        return {"sum_sq_disp": float("nan"), "rmsd_disp": float("nan")}

    disp = pos_final - pos_init
    sq = np.sum(disp**2, axis=1)
    return {
        "sum_sq_disp": float(np.sum(sq)),
        "rmsd_disp": float(np.sqrt(np.mean(sq))),
    }

_PERIODIC_TABLE = {
    1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O",
    9: "F", 10: "Ne", 11: "Na", 12: "Mg", 13: "Al", 14: "Si", 15: "P",
    16: "S", 17: "Cl", 18: "Ar", 19: "K", 20: "Ca", 21: "Sc", 22: "Ti",
    23: "V", 24: "Cr", 25: "Mn", 26: "Fe", 27: "Co", 28: "Ni", 29: "Cu",
    30: "Zn", 31: "Ga", 32: "Ge", 33: "As", 34: "Se", 35: "Br", 36: "Kr",
    37: "Rb", 38: "Sr", 39: "Y", 40: "Zr", 41: "Nb", 42: "Mo", 43: "Tc",
    44: "Ru", 45: "Rh", 46: "Pd", 47: "Ag", 48: "Cd", 49: "In", 50: "Sn",
    51: "Sb", 52: "Te", 53: "I", 54: "Xe", 55: "Cs", 56: "Ba", 57: "La",
    58: "Ce", 59: "Pr", 60: "Nd", 61: "Pm", 62: "Sm", 63: "Eu", 64: "Gd",
    65: "Tb", 66: "Dy", 67: "Ho", 68: "Er", 69: "Tm", 70: "Yb", 71: "Lu",
    72: "Hf", 73: "Ta", 74: "W", 75: "Re", 76: "Os", 77: "Ir", 78: "Pt",
    79: "Au", 80: "Hg", 81: "Tl", 82: "Pb", 83: "Bi", 84: "Po", 85: "At",
    86: "Rn", 87: "Fr", 88: "Ra", 89: "Ac", 90: "Th", 91: "Pa", 92: "U",
    93: "Np", 94: "Pu", 95: "Am", 96: "Cm", 97: "Bk", 98: "Cf", 99: "Es",
    100: "Fm", 101: "Md", 102: "No", 103: "Lr",
}


def _crystal_atomic_number_to_symbol(num: int) -> str | None:
    """Convert CRYSTAL atomic number to element symbol.

    CRYSTAL uses numbers >=200 to indicate atoms with effective core
    potentials (ECP): atomic_number = 200 + Z, where Z is the real
    element number.  E.g. 238 -> Sr (Z=38) with ECP, not U (Z=92).
    """
    z = num - 200 if num >= 200 else num
    return _PERIODIC_TABLE.get(z)


def is_properties_output(path: Path) -> bool:
    """Check if a CRYSTAL output file contains only PROPERTIES calculation
    (without the preceding CRYSTAL SCF section)."""
    try:
        with open(path, "r") as f:
            content = f.read()
    except Exception:
        return False

    has_properties_marker = (
        "CRYSTAL - PROPERTIES" in content
        or "RESTART WITH NEW K POINTS NET" in content
    )
    has_scf_marker = "SCF ENDED" in content or (
        "TOTAL ENERGY" in content and "CONVERGENCE ON ENERGY" in content
    )
    return has_properties_marker and not has_scf_marker


def _parse_properties_only(path: Path, phonon_cache: dict | None = None) -> dict:
    results: dict = {
        "bandgap": float("nan"),
        "duration": float("nan"),
        "sum_sq_disp": float("nan"),
        "rmsd_disp": float("nan"),
        "chemical_formula": "",
        "techs_1_FMIXING": "",
        "techs_2": "",
        "t1": "",
        "t5": "",
        "k": float("nan"),
        "H": "",
        "smear": float("nan"),
        "spin": float("nan"),
        "optgeom": False,
        "num_opt_cycles": 0,
        "seebeck_coefficient_uvk": float("nan"),
        "mu_ev": float("nan"),
        "temperature_k": float("nan"),
        "total_energy": float("nan"),
        "fermi_energy": float("nan"),
        "program_finished": None,
        "scf_converged": None,
    }

    with open(path, "r") as f:
        content = f.read()

    program_finished = _PROPS_TIMING.search(content) is not None
    results["program_finished"] = program_finished
    subtype = refine_crystal_properties_type(path.parent, path)
    transport = transport_summary(path.parent) if subtype == "transport" else {}
    side = side_properties(path.parent) if subtype in ("electron", "elastic", "transport") else {}
    result_ready, result_message = _crystal_result_ready(
        path, subtype, False, None, None, content, prop_stage=True, phonon_cache=phonon_cache,
        transport=transport, spectra=side.get("crystal_spectra")
    )

    duration_match = re.search(r"TOTAL CPU TIME\s*=\s*([\d.]+)", content)
    if duration_match:
        try:
            results["duration"] = round(float(duration_match.group(1)) / 3600, 2)
        except ValueError:
            pass

    bandgap_match = re.findall(
        r"(DIRECT|INDIRECT) ENERGY BAND GAP:\s*([.\d]*)", content
    )
    if bandgap_match:
        try:
            results["bandgap"] = float(bandgap_match[-1][1])
        except (ValueError, IndexError):
            pass
    elif "CONDUCTING STATE" in content:
        results["bandgap"] = 0.0

    results.update(transport)
    results.update(side)

    atom_block = re.search(
        r"ATOM\s+N\.AT\.\s+SHELL\s+X\(A\)\s+Y\(A\)\s+Z\(A\)\s+EXAD\s+N\.ELECT\.\s*\n([\s\S]*?)\n\s*\*{2,}",
        content,
    )
    if atom_block:
        atom_lines = atom_block.group(1).strip().split("\n")
        symbols = []
        for line in atom_lines:
            line = line.strip()
            if not line or line.startswith("*"):
                continue
            parts = line.split()
            if len(parts) >= 4:
                token = parts[2].strip()
                if token.isdigit():
                    converted = _crystal_atomic_number_to_symbol(int(token))
                    symbol = converted if converted else token
                else:
                    symbol = token
                symbols.append(symbol)
        if symbols:
            from collections import Counter
            from math import gcd as math_gcd
            from functools import reduce
            from dft_organizer.ase_utils import FORMULA_SEQUENCE
            _ELEM_SET = set(FORMULA_SEQUENCE)
            normalized = []
            for s in symbols:
                if s in _ELEM_SET:
                    normalized.append(s)
                else:
                    matched = False
                    for el in _ELEM_SET:
                        if el.upper() == s.upper() and len(el) == len(s):
                            normalized.append(el)
                            matched = True
                            break
                    if not matched:
                        normalized.append(s)
            counts = Counter(normalized)
            g = reduce(math_gcd, counts.values()) if len(counts) > 1 else list(counts.values())[0]
            ordered = [x for x in FORMULA_SEQUENCE if x in counts] + [
                x for x in counts if x not in FORMULA_SEQUENCE
            ]
            results["chemical_formula"] = "".join(
                f"{s}{'' if (counts[s] // g) == 1 else str(counts[s] // g)}"
                for s in ordered
            )

    vec_block = re.search(
        r"DIRECT LATTICE VECTOR COMPONENTS \(ANGSTROM\)\s*\n"
        r"\s*([\d.E+-]+)\s+([\d.E+-]+)\s+([\d.E+-]+)\s*\n"
        r"\s*([\d.E+-]+)\s+([\d.E+-]+)\s+([\d.E+-]+)\s*\n"
        r"\s*([\d.E+-]+)\s+([\d.E+-]+)\s+([\d.E+-]+)",
        content,
    )
    if vec_block:
        try:
            cell = np.array([
                [float(vec_block.group(i)) for i in range(1, 4)],
                [float(vec_block.group(i)) for i in range(4, 7)],
                [float(vec_block.group(i)) for i in range(7, 10)],
            ])
            a, b, c, alpha, beta, gamma = cell_to_cellpar(cell)
            results["a"] = round(float(a), 2)
            results["b"] = round(float(b), 2)
            results["c"] = round(float(c), 2)
            results["alpha"] = round(float(alpha), 2)
            results["beta"] = round(float(beta), 2)
            results["gamma"] = round(float(gamma), 2)
        except Exception:
            pass

    lat_match = re.search(
        r"A\s*=\s*([\d.]+)\s*B\s*=\s*([\d.]+)\s*C\s*=\s*([\d.]+)\s*"
        r"ALPHA\s*=\s*([\d.]+)\s*BETA\s*=\s*([\d.]+)\s*GAMMA\s*=\s*([\d.]+)",
        content,
    )
    if lat_match and "a" not in results:
        try:
            results["a"] = round(float(lat_match.group(1)), 2)
            results["b"] = round(float(lat_match.group(2)), 2)
            results["c"] = round(float(lat_match.group(3)), 2)
            results["alpha"] = round(float(lat_match.group(4)), 2)
            results["beta"] = round(float(lat_match.group(5)), 2)
            results["gamma"] = round(float(lat_match.group(6)), 2)
        except Exception:
            pass

    _set_exit_status(results, program_finished, None, result_ready, result_message)

    return results


def _crystal_unreadable(path: Path, error: Exception) -> dict:
    """Placeholder summary for an OUTPUT pycrystal cannot read."""
    print(f"CRYSTAL OUTPUT file: {path} is not readable!")
    results = {
        "bandgap": float("nan"),
        "duration": float("nan"),
        "sum_sq_disp": float("nan"),
        "rmsd_disp": float("nan"),
        "chemical_formula": "",
        "techs_1_FMIXING": "",
        "techs_2": "",
        "t1": "",
        "t5": "",
        "k": float("nan"),
        "H": "",
        "smear": float("nan"),
        "spin": float("nan"),
        "optgeom": False,
        "num_opt_cycles": 0,
        "seebeck_coefficient_uvk": float("nan"),
        "mu_ev": float("nan"),
        "temperature_k": float("nan"),
        "total_energy": float("nan"),
        "fermi_energy": float("nan"),
        "program_finished": None,
        "scf_converged": None,
        "scf_iterations_total": None,
        "scf_iterations_last": None,
        "ionic_steps": None,
        "exit_status": 1,
        "exit_message": f"CRYSTAL output could not be parsed: {error}",
    }
    return round_floats(results, 2)


def crystal_properties(content):
    """Expose additional parsed CRYSTAL properties at their printed precision."""
    row = {}
    elastic = content.get("elastic") or {}
    for key in ("K_V", "G_V", "K_R", "G_R", "K", "G", "E", "v"):
        value = elastic.get(key)
        if value is not None and math.isfinite(value):
            row[f"elastic_{key}"] = value
    nested = {}
    for section, keys in (
        ("elastic", ("elastic_constants", "elastic_moduli")),
        ("phonons", ("td", "born_charges", "ir_active", "raman_active")),
        ("optics", ("refrind", "birefringence")),
        ("electrons", ("bands", "dos")),
    ):
        for key in keys:
            value = (content.get(section) or {}).get(key)
            if value is not None and (not hasattr(value, "__len__") or len(value)):
                nested[key] = value
    phonons = content.get("phonons") or {}
    if phonons.get("zpe") is not None:
        row["crystal_zpe_ev"] = phonons["zpe"]
    if nested:
        row["crystal_properties"] = nested
    return row


def parse_crystal_output(path: Path, *, phonon_cache: dict | None = None) -> dict:
    try:
        co = CRYSTOUT(str(path))
        content: dict = co.info
    except CRYSTOUT_Error as e:
        if "PROPERTIES output with insufficient information" in str(e):
            print(f"CRYSTAL OUTPUT file: {path} is PROPERTIES-only, parsing manually")
            raw = _parse_properties_only(path, phonon_cache)
            if "transport_details" in raw or "crystal_spectra" in raw:
                return raw
            return round_floats(raw, 2)
        return _crystal_unreadable(path, e)
    except Exception as e:
        # pycrystal raises bare ValueError/KeyError/IndexError on damaged
        # outputs; one broken file must not fail the whole report
        return _crystal_unreadable(path, e)

    results: dict = {}

    # INPUT parameters from obj.info
    try:
        # results["techs_0_TOLINTEG"] = content.get("techs", [""])[0]
        results["techs_1_FMIXING"] = content.get("techs", ["", ""])[1]
    except IndexError:
        pass
    results["techs_2"] = content.get("techs", ["", "", ""])

    if "optgeom" in co.info.keys():
        if co.info["optgeom"] != []:
            results["optgeom"] = True
        num_opt_cycles = count_optimization_cycles(str(path))
        results["num_opt_cycles"] = num_opt_cycles
    else:
        results["optgeom"] = False
        results["num_opt_cycles"] = 0

    if len(results["techs_2"]) > 2:
        if 'by' in results["techs_2"][2]:
            results["techs_2"] = results["techs_2"][2]
        else:
            results["techs_2"] = ""
    else:
        results["techs_2"] = ""

    # input parms
    input_params = ["MAXCYCLE", "TOLDEE", "TOLLDENS", "TOLLGRID", "SHRINK", "TOLINTEG"]
    for p in input_params:
        match = re.search(rf'{p}\n([^\n]+)', content['input'])
        if match:
            results[p] = match.group(1)

    try:
        # results["techs_3_smear"] = content.get("techs", ["", "", "", ""])[3]
        results["t1"] = content.get("tol", [""])[0]
        results["t5"] = content.get("tol", [""])[-1]
        results["k"] = content.get("k", [float("nan")])[0]
        results["H"] = content.get("H", "")
        results["smear"] = content.get("smear", float("nan"))
        results["spin"] = float(content.get("spin", float("nan")))
    except TypeError:
        pass

    # duration
    try:
        results["duration"] = float(content.get("duration", float("nan")))
    except Exception:
        results["duration"] = float("nan")

    # physics results (pycrystal reports energy already converted to eV)
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        text = ""
    ncycles = content.get("ncycles") or []
    optgeom = bool(content.get("optgeom"))
    try:
        energy = float(content.get("energy")) if content.get("energy") is not None else None
    except (TypeError, ValueError):
        energy = None
    ion_converged = content.get("ion_conv")
    program_finished = content.get("finished")
    scf_converged = _last_scf_converged(text)

    results["total_energy"] = energy
    results["fermi_energy"] = _fermi_energy_from_text(text)
    forces = _forces_from_text(text)
    if forces is not None:
        results["final_forces"] = forces
        results["force_unit"] = "Hartree/Bohr"
    results["program_finished"] = program_finished
    results["scf_converged"] = scf_converged
    results["scf_iterations_total"] = int(sum(ncycles)) if ncycles else None
    results["scf_iterations_last"] = int(ncycles[-1]) if ncycles else None
    results["ionic_steps"] = len(ncycles) if optgeom else None

    prop_stage = path.name.upper() == "OUTPUT_PROP"
    allow_side_files = prop_stage or not (path.parent / "OUTPUT_prop").is_file()
    subtype = refine_crystal_properties_type(
        path.parent, path, allow_side_files=allow_side_files
    )
    transport = transport_summary(path.parent) if subtype == "transport" else {}
    side = side_properties(path.parent) if subtype in ("electron", "elastic", "transport") else {}
    result_ready, result_message = _crystal_result_ready(
        path, subtype, optgeom, ion_converged, energy, text,
        prop_stage=prop_stage, allow_side_files=allow_side_files, phonon_cache=phonon_cache,
        transport=transport, spectra=side.get("crystal_spectra"),
    )

    if subtype == "elastic" and not optgeom and (content.get("elastic") or {}).get("elastic_constants"):
        result_ready = True

    # band gap
    bandgap = float("nan")
    cond = content.get("conduction")
    if isinstance(cond, list) and cond:
        bg = cond[-1].get("band_gap", None)
        if bg is not None:
            bandgap = float(bg)
    results["bandgap"] = bandgap

    # last structure: cell > cellpar
    structs = content.get("structures", [])
    try:
        if structs:
            ase_obj = structs[-1]
            a, b, c, alpha, beta, gamma = cell_to_cellpar(ase_obj.get_cell())  # [a,b,c,alpha,beta,gamma]
            results["a"] = round(float(a), 2)
            results["b"] = round(float(b), 2)
            results["c"] = round(float(c), 2)
            results["alpha"] = round(float(alpha), 2)
            results["beta"] = round(float(beta), 2)
            results["gamma"] = round(float(gamma), 2)
            results["chemical_formula"] = get_formula(ase_obj, find_gcd=True)
            if optgeom and ion_converged is True:
                results["cell"] = ase_obj.cell.array.tolist()
                results["positions"] = ase_obj.positions.tolist()
                results["numbers"] = ase_obj.numbers.tolist()
            try:
                import spglib
                dataset = spglib.get_symmetry_dataset((
                    ase_obj.get_cell(), ase_obj.get_scaled_positions(), ase_obj.get_atomic_numbers(),
                ))
                if dataset is not None:
                    results["space_group"] = dataset.number
            except Exception:
                pass
        else:
            raise KeyError
    except Exception:
        results["a"] = float("nan")
        results["b"] = float("nan")
        results["c"] = float("nan")
        results["alpha"] = float("nan")
        results["beta"] = float("nan")
        results["gamma"] = float("nan")
        results["chemical_formula"] = ""

    # displacement metrics
    results.update(_structure_displacement(structs if isinstance(structs, list) else []))

    _set_exit_status(results, program_finished, scf_converged, result_ready, result_message)

    # Energy, Fermi level and forces keep their precision in the machine report
    summary = round_floats(results, 2)
    for key in ("total_energy", "fermi_energy", "final_forces", "cell", "positions"):
        if results.get(key) is not None:
            summary[key] = results[key]
    summary.update(crystal_properties(content))
    summary.update(transport)
    summary.update(side)
    return summary


if __name__ == "__main__":
    res = parse_crystal_output(
        Path("/data/aiida_crystal_base/0a/2f/a4e3-fb3e-4419-b02f-b1a50c762872/OUTPUT")
    )
    print(res)
