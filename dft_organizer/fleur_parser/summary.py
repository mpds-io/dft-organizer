import re
import math
from pathlib import Path

import numpy as np
from masci_tools.io.parsers.fleur import outxml_parser
from ase.io import read
from ase.geometry import cell_to_cellpar

from dft_organizer.ase_utils import get_formula 

_HARTREE_TO_EV = 27.2114


def round_floats(obj, ndigits: int = 2):
    """Recursively round all numeric values in dict/list/tuple to ndigits; keep NaN/Inf."""
    if isinstance(obj, dict):
        return {k: round_floats(v, ndigits) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        t = [round_floats(v, ndigits) for v in obj]
        return t if isinstance(obj, list) else tuple(t)

    if isinstance(obj, np.generic):
        obj = obj.item()

    if isinstance(obj, bool):
        return obj

    if isinstance(obj, (int, float)):
        if isinstance(obj, float) and not math.isfinite(obj):
            return obj
        if isinstance(obj, int):
            return obj
        return round(float(obj), ndigits)

    return obj


def _nan_cellpar_results() -> dict:
    return {
        "a": float("nan"),
        "b": float("nan"),
        "c": float("nan"),
        "alpha": float("nan"),
        "beta": float("nan"),
        "gamma": float("nan"),
        "chemical_formula": "",
    }


def parse_fleur_out_xml(filename: Path) -> dict:
    """
    Parse FLEUR out.xml file using masci_tools and return results dictionary
    """
    try:
        parsed_data = outxml_parser(filename)
    except Exception as e:
        results = {"duration": float("nan"), 
                "bandgap": float("nan"),                 
                "a": float("nan"),
                "b": float("nan"),
                "c": float("nan"),
                "alpha": float("nan"),
                "beta": float("nan"),
                "gamma": float("nan"),
                "chemical_formula": float("nan"),
                "total_energy": float("nan"),
                "fermi_energy": float("nan"),
                "scf_converged": None,
                "scf_iterations_total": None,
                "scf_iterations_last": None,
                "exit_status": 1,
                "exit_message": f"FLEUR out.xml could not be parsed: {e}"
                }
        print(f"Error parsing file {filename}: {e}")
        return results

    results = {}

    # CPU time: walltime in sec -> in hours
    walltime_sec = parsed_data.get("walltime", float("nan"))
    results["duration"] = walltime_sec / 3600 if walltime_sec else float("nan")

    results["bandgap"] = parsed_data.get("bandgap", float("nan"))

    # physics results; masci_tools returns ``energy`` in eV and
    # ``fermi_energy`` in Hartree
    energy = parsed_data.get("energy")
    if energy is None:
        energy_hartree = parsed_data.get("energy_hartree")
        try:
            energy = (
                float(energy_hartree) * _HARTREE_TO_EV
                if energy_hartree is not None
                else None
            )
        except (TypeError, ValueError):
            energy = None
    results["total_energy"] = energy
    fermi = parsed_data.get("fermi_energy")
    try:
        results["fermi_energy"] = (
            round(float(fermi) * _HARTREE_TO_EV, 6) if fermi is not None else None
        )
    except (TypeError, ValueError):
        results["fermi_energy"] = None
    for key, source in (
        ("scf_iterations_total", "number_of_iterations_total"),
        ("scf_iterations_last", "number_of_iterations"),
    ):
        value = parsed_data.get(source)
        try:
            results[key] = int(value) if value is not None else None
        except (TypeError, ValueError):
            results[key] = None
    denconv = parsed_data.get("density_convergence")
    try:
        results["scf_converged"] = (
            float(denconv) < 1e-4 if denconv is not None else None
        )
    except (TypeError, ValueError):
        results["scf_converged"] = None
    spins = parsed_data.get("spin_dependent_charge_total")
    if isinstance(spins, (list, tuple)) and len(spins) == 2:
        try:
            results["magnetic_moment"] = round(abs(float(spins[0]) - float(spins[1])), 4)
        except (TypeError, ValueError):
            pass
    results["exit_status"] = 0 if energy is not None else 1
    if results["exit_status"]:
        results["exit_message"] = "Calculation did not finish: no final energy"

    results["fleur_modes"] = parsed_data.get("fleur_modes", {})

    # structure -> cellpar columns
    try:
        ase_obj = read(filename, format="fleur-outxml")
        a, b, c, alpha, beta, gamma = cell_to_cellpar(ase_obj.get_cell())  
        results.update(
            {
                "a": float(a),
                "b": float(b),
                "c": float(c),
                "alpha": float(alpha),
                "beta": float(beta),
                "gamma": float(gamma),
                "chemical_formula": get_formula(ase_obj, find_gcd=True)
            }
        )
        try:
            import spglib
            dataset = spglib.get_symmetry_dataset((
                ase_obj.get_cell(), ase_obj.get_positions(), ase_obj.get_atomic_numbers(),
            ))
            if dataset is not None:
                results["space_group"] = dataset.number
        except Exception:
            pass
    except Exception as e:
        print(f"Error reading structure from file {filename}: {e}")
        results.update(_nan_cellpar_results())
        results["sum_sq_disp"] = float("nan")
        results["rmsd_disp"] = float("nan")
        results["chemical_formula"] = ""
        return round_floats(results, 2)

    # displacement metrics
    inp_path = filename.parent / "inp.xml"
    if inp_path.is_file():
        disp = {"sum_sq_disp": 0.0, "rmsd_disp": 0.0}
        results.update(disp)
    else:
        results["sum_sq_disp"] = float("nan")
        results["rmsd_disp"] = float("nan")

    return round_floats(results, 2)


def parse_fleur_output(filename: Path) -> dict:
    """
    Parse FLEUR output file and return results dictionary
    """
    if filename.suffix == ".xml":
        return parse_fleur_out_xml(filename)

    try:
        with open(filename, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
    except Exception as e:
        print(f"Error reading file {filename}: {e}")
        return {}

    results = {}
    results.update(_nan_cellpar_results())

    time_match = re.search(r"Total execution time:\s*(\d+)sec", content)
    results["duration"] = float(time_match.group(1)) / 3600 if time_match else float("nan")

    bandgap_match = re.search(r"bandgap\s*:\s*([\d\.E+-]+)\s*htr", content, re.IGNORECASE)
    if not bandgap_match:
        bandgap_match = re.search(
            r"FERHIS:\s*Fermi-Energy by histogram:\s*bandgap\s*:\s*([\d\.E+-]+)\s*htr",
            content,
            re.IGNORECASE,
        )
    results["bandgap"] = float(bandgap_match.group(1)) * 27.2114 if bandgap_match else float("nan")

    results["sum_sq_disp"] = float("nan")
    results["rmsd_disp"] = float("nan")
    results["total_energy"] = float("nan")
    results["fermi_energy"] = float("nan")
    results["exit_status"] = 1
    results["exit_message"] = (
        "Text FLEUR output does not contain the final energy; parse out.xml instead"
    )

    return round_floats(results, 2)
