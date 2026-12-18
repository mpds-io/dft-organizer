from __future__ import annotations

import re
from io import BytesIO
import math
import xml.etree.ElementTree as ET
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


_FATAL_MARKERS = ("MPI_ABORT was invoked", "juDFT", "Error in ")
_OUT_ERROR_SUCCESS = "Run finished successfully"
_MIN_DISTANCE = re.compile(r'minDistance="\s*([\d.Ee+-]+)"')


def _out_xml_complete(filename: Path) -> bool | None:
    """True when the XML parses to a ``fleurOutput`` root, False when it is
    truncated, None when it cannot be read at all."""
    try:
        root = ET.parse(filename).getroot()
    except ET.ParseError:
        return False
    except OSError:
        return None
    return root.tag == "fleurOutput"


def _completion_marker(filename: Path) -> bool:
    """The ``endDateAndTime`` element is written when FLEUR finishes normally."""
    try:
        text = filename.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return "<endDateAndTime" in text


def _relaxation_done(directory: Path) -> bool:
    """A normal stop can also mean FLEUR only proposed the next displacement."""
    states = []
    for name in ("out.error", "out", "stdout"):
        try:
            text = (directory / name).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        last_run = text.rsplit(_OUT_ERROR_SUCCESS, 1)[-1]
        messages = re.findall(r"Structural relaxation:\s*(Done|new displacements generated)", last_run)
        if messages:
            states.append(messages[-1] == "Done")
    return bool(states) and all(states)


def _out_error_terminal_state(filename: Path) -> tuple[str | None, str | None]:
    """``('success'|'fatal', marker)`` of the LAST terminal event in the
    neighboring ``out.error``, by position: the file holds warnings and
    intermediate messages even for successful runs, and a fatal error after
    a success marker still terminates the run abnormally. ``(None, None)``
    when the file is absent or carries no terminal message."""
    try:
        text = (filename.parent / "out.error").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None, None
    events: list[tuple[int, str, str | None]] = []
    for match in re.finditer(re.escape(_OUT_ERROR_SUCCESS), text):
        events.append((match.end(), "success", None))
    for marker in _FATAL_MARKERS:
        for match in re.finditer(re.escape(marker), text):
            events.append((match.end(), "fatal", marker))
    if not events:
        return None, None
    events.sort(key=lambda event: event[0])
    return events[-1][1], events[-1][2]


_ITERATION_TAG = re.compile(r"<iteration\b[^>]*>")


def _iteration_counts(filename: Path) -> tuple[int | None, int | None]:
    """(steps of the current run, cumulative) from the last full ``<iteration>``
    tag: ``numberForCurrentRun`` counts the steps of the run the iteration
    belongs to, ``overallNumber`` continues across restart runs. The last
    complete tag is used, so a truncated XML keeps its counters."""
    try:
        text = filename.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None, None
    tags = _ITERATION_TAG.findall(text)
    if not tags:
        return None, None
    tag = tags[-1]
    run = re.search(r'numberForCurrentRun="\s*(\d+)"', tag)
    overall = re.search(r'overallNumber="\s*(\d+)"', tag)
    return (
        int(run.group(1)) if run else None,
        int(overall.group(1)) if overall else None,
    )


def _last_density_distance(filename: Path) -> float | None:
    """Some relaxation modes omit the residual from masci-tools output."""
    try:
        iterations = ET.parse(filename).findall(".//iteration")
        if not iterations:
            return None
        charges = iterations[-1].findall("densityConvergence/chargeDensity")
        distances = [float(node.attrib["distance"]) for node in charges]
        if distances and all(math.isfinite(x) and x >= 0 for x in distances):
            return max(distances)
    except (OSError, ET.ParseError, KeyError, ValueError):
        pass
    return None


def _inp_min_distance(filename: Path) -> float | None:
    """Density convergence threshold of this run: from the neighboring
    ``inp.xml`` when present, otherwise from the input embedded in the
    ``<scfLoop>`` header of ``out.xml`` itself."""
    try:
        match = _MIN_DISTANCE.search((filename.parent / "inp.xml").read_text(errors="ignore"))
    except OSError:
        match = None
    if not match:
        try:
            match = _MIN_DISTANCE.search(filename.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            return None
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _round_summary(results: dict) -> dict:
    """Round the summary but keep the density residual exact (values ~1e-9),
    the energy and Fermi level unrounded for the machine report and the
    forces at their printed precision."""
    rounded = round_floats(results, 2)
    for key in ("scf_min_distance", "scf_residual", "total_energy", "fermi_energy", "final_forces", "cell", "positions"):
        if results.get(key) is not None:
            rounded[key] = results[key]
    return rounded


def _summary_xml(filename: Path) -> bytes | None:
    """Validate large XML streams and retain the first and last two SCF steps.

    Both masci-tools and ASE otherwise build full trees for all iterations
    several times. The report reads the final step and its explicit counters.
    On a broken or unfamiliar document use the original recovery path.
    """
    from lxml import etree

    try:
        if filename.stat().st_size < 2_000_000:
            return None
        stream = etree.iterparse(str(filename), events=("end",), tag="iteration",
                                 resolve_entities=False, no_network=True)
        trimmed = False
        for _, step in stream:
            parent = step.getparent()
            if parent is None or parent.tag != "scfLoop":
                return None
            previous = step.getprevious()
            older = previous.getprevious() if previous is not None else None
            if (older is not None and older.tag == "iteration"
                    and older.getprevious() is not None and older.getprevious().tag == "iteration"):
                parent.remove(older)
                trimmed = True
        if trimmed and stream.root.tag == "fleurOutput":
            return etree.tostring(stream.root, encoding="UTF-8", xml_declaration=True)
    except (OSError, etree.XMLSyntaxError):
        pass
    return None


def parse_fleur_out_xml(filename: Path) -> dict:
    """
    Parse FLEUR out.xml file using masci_tools and return results dictionary
    """
    xml = _summary_xml(filename)
    try:
        parsed_data = outxml_parser(BytesIO(xml) if xml else filename)
    except Exception as e:
        results = {"duration": float("nan"), 
                "bandgap": float("nan"),                 
                "a": float("nan"),
                "b": float("nan"),
                "c": float("nan"),
                "alpha": float("nan"),
                "beta": float("nan"),
                "gamma": float("nan"),
                "chemical_formula": None,
                "total_energy": float("nan"),
                "fermi_energy": float("nan"),
                "program_finished": None,
                "scf_residual": None,
                "scf_converged": None,
                "scf_iterations_total": None,
                "scf_iterations_last": None,
                "exit_status": 1,
                "exit_message": f"FLEUR out.xml could not be parsed: {e}"
                }
        print(f"Error parsing file {filename}: {e}")
        return _round_summary(results)

    results = {}

    # CPU time: walltime in sec -> in hours; a negative walltime (broken
    # start/end dates of an aborted run) is unusable for the report
    walltime_sec = parsed_data.get("walltime", float("nan"))
    results["duration"] = walltime_sec / 3600 if walltime_sec and walltime_sec > 0 else float("nan")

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
    run_steps, cumulative_steps = _iteration_counts(filename)
    results["scf_iterations_total"] = cumulative_steps
    results["scf_iterations_last"] = run_steps
    denconv = parsed_data.get("density_convergence")
    if denconv is None:
        denconv = _last_density_distance(BytesIO(xml) if xml else filename)
    try:
        results["scf_residual"] = float(denconv) if denconv is not None else None
    except (TypeError, ValueError):
        results["scf_residual"] = None
    # Compare the actual density residual with the threshold of THIS run when
    # it is available; without a threshold (minDistance=0 or no inp.xml) the
    # SCF convergence stays undetermined
    min_distance = _inp_min_distance(filename)
    results["scf_min_distance"] = min_distance
    if (results["scf_residual"] is None or not math.isfinite(results["scf_residual"])
            or results["scf_residual"] < 0 or not min_distance
            or not math.isfinite(min_distance) or min_distance <= 0):
        results["scf_converged"] = None
    else:
        results["scf_converged"] = results["scf_residual"] < min_distance
    # Forces of the representative atoms, in the units of the XML
    force_atoms = parsed_data.get("force_atoms")
    if force_atoms:
        try:
            results["final_forces"] = [
                [float(fx), float(fy), float(fz)] for _atom, (fx, fy, fz) in force_atoms
            ]
            results["force_unit"] = parsed_data.get("force_units") or "Htr/bohr"
        except (TypeError, ValueError):
            pass

    spins = parsed_data.get("spin_dependent_charge_total")
    if isinstance(spins, (list, tuple)) and len(spins) == 2:
        try:
            results["magnetic_moment"] = round(abs(float(spins[0]) - float(spins[1])), 4)
        except (TypeError, ValueError):
            pass
    # File-derived status: the XML completeness, the neighboring out.error
    # and the presence of the final energy decide between 0, 1 and unknown
    complete = True if xml else _out_xml_complete(filename)
    terminal_kind, terminal_marker = _out_error_terminal_state(filename)
    finished = _completion_marker(filename) or terminal_kind == "success"
    results["program_finished"] = complete is True and terminal_kind != "fatal" and finished
    if complete is False:
        results["exit_status"] = 1
        results["exit_message"] = "FLEUR out.xml is truncated; results may be incomplete"
    elif terminal_kind == "fatal":
        results["exit_status"] = 1
        results["exit_message"] = f"FLEUR did not finish successfully ({terminal_marker} in out.error)"
    elif not finished:
        results["exit_status"] = 1
        results["exit_message"] = (
            "FLEUR did not finish normally (no endDateAndTime completion marker)"
        )
    elif (parsed_data.get("fleur_modes") or {}).get("dos") and filename.with_name("Local.1").is_file() and results["scf_converged"] is not False:
        # A DOS-only stage does not compute a new SCF energy. Its result
        # remains unconfirmed until the transport reader validates Local.X.
        results["exit_status"] = None
        results["exit_message"] = "DOS output awaiting transport validation"
    elif energy is None:
        results["exit_status"] = 1
        results["exit_message"] = "Calculation did not finish: no final energy"
    elif results["scf_converged"] is False:
        results["exit_status"] = 1
        results["exit_message"] = (
            f"Electronic SCF convergence was not reached "
            f"(density residual {results['scf_residual']} >= threshold {min_distance})"
        )
    elif results["scf_converged"] is None:
        results["exit_status"] = None
        results["exit_message"] = "Cannot verify SCF convergence without a valid residual and threshold"
    elif complete is True and energy is not None:
        results["exit_status"] = 0
    else:
        results["exit_status"] = None
        results["exit_message"] = "Could not determine: program completion"

    results["fleur_modes"] = parsed_data.get("fleur_modes", {})

    # structure -> cellpar columns
    try:
        # ase-fleur applies the embedded relaxation displacements via
        # masci-tools. Without them the reader can return the input geometry.
        ase_obj = read(BytesIO(xml) if xml else filename, format="fleur-outxml", index=-1, read_eigenvalues=False)
        if results["exit_status"] == 0 and results["fleur_modes"].get("relax"):
            results["ion_converged"] = _relaxation_done(filename.parent)
            if results["ion_converged"]:
                final = filename.with_name("struct-relax.xsf")
                relaxed = None
                if final.is_file():
                    try:
                        candidate = read(final, format="xsf", index=-1)
                        if (not np.array_equal(candidate.numbers, ase_obj.numbers)
                                or not np.isfinite(candidate.positions).all()
                                or not np.isfinite(candidate.cell.array).all()
                                or candidate.get_volume() <= 0):
                            raise ValueError("Invalid final FLEUR structure")
                        relaxed = candidate
                    except Exception as exc:
                        # Keep the XML summary even if the optional XSF is corrupt.
                        results["structure_error"] = f"{final.name}: {exc}"
                elif ET.parse(BytesIO(xml) if xml else filename).find(".//relaxation/displacements/displace") is not None:
                    relaxed = ase_obj
                if relaxed is not None:
                    ase_obj = relaxed
                    results.update(
                        cell=ase_obj.cell.array.tolist(),
                        positions=ase_obj.positions.tolist(),
                        numbers=ase_obj.numbers.tolist(),
                    )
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
                ase_obj.get_cell(), ase_obj.get_scaled_positions(), ase_obj.get_atomic_numbers(),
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
        return _round_summary(results)

    # displacement metrics
    inp_path = filename.parent / "inp.xml"
    if inp_path.is_file():
        disp = {"sum_sq_disp": 0.0, "rmsd_disp": 0.0}
        results.update(disp)
    else:
        results["sum_sq_disp"] = float("nan")
        results["rmsd_disp"] = float("nan")

    return _round_summary(results)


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

    # The text fallback of modern FLEUR runs still prints the final energy
    # and the execution time; the XML stays the primary source
    energy_matches = re.findall(r"total energy=\s*([-\d.Ee+]+)\s*htr", content, re.IGNORECASE)
    energy = float(energy_matches[-1]) * _HARTREE_TO_EV if energy_matches else None
    results["total_energy"] = energy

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
    if "total_energy" not in results:
        results["total_energy"] = float("nan")
    results["fermi_energy"] = float("nan")
    terminal_kind, terminal_marker = _out_error_terminal_state(filename)
    results["program_finished"] = bool(time_match) and terminal_kind != "fatal"
    results["scf_residual"] = None
    results["scf_converged"] = None
    if terminal_kind == "fatal":
        results["exit_status"] = 1
        results["exit_message"] = f"FLEUR did not finish successfully ({terminal_marker} in out.error)"
    elif energy is None:
        results["exit_status"] = 1
        results["exit_message"] = (
            "Text FLEUR output does not contain the final energy; parse out.xml instead"
        )
    elif not time_match:
        results["exit_status"] = 1
        results["exit_message"] = "Text FLEUR output has no execution time block"
    else:
        results["exit_status"] = None
        results["exit_message"] = "Cannot verify SCF convergence from text output"

    return round_floats(results, 2)
