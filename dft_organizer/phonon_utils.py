"""Phonon utilities: extract frequencies from AiiDA WorkChains and integrate thermodynamic properties."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

PHONON_SYMPREC = 1e-3  # Angstrom, for reporting only.
DEFAULT_MESH = [8, 8, 8]
DEFAULT_THRESHOLD_CM1 = -1.67
VaspToCm = 521.4708336735473
_EV_TO_CM1 = 8065.544
_MEV_TO_CM1 = 8.065544
_THZ_TO_CM1 = 33.35641
_MAX_PHONON_CM1 = 4000.0

_CRYSTAL_SYSTEMS = {
    (1, 2): "a",
    (3, 15): "m",
    (16, 74): "o",
    (75, 142): "t",
    (143, 194): "h",
    (195, 230): "c",
}


# Verified against the campaign force-order audit (2026-11-01).
INVALID_PHONON_RESULTS = {
    "500a10b7-9019-4bf3-be17-9ca1d2a56b20":
        "Stored force constants use incorrect atom order; audited replacement required",
}


def validate_phonon_result(node, force_constants_override=None):
    reason = INVALID_PHONON_RESULTS.get(str(getattr(node, "uuid", "")))
    if reason and force_constants_override is None:
        raise ValueError(f"Invalid phonon result {node.uuid}: {reason}")


def load_audited_force_constants(node, fc_path, audit_path):
    """Require source UUID, exact artifact path and SHA256 before using an NPZ."""
    import hashlib
    import json
    from pathlib import Path

    fc_path = Path(fc_path).resolve()
    audit_path = Path(audit_path).resolve()
    rows = json.loads(audit_path.read_text())
    matches = [row for row in rows if row.get("source_phonon_uuid") == str(node.uuid)
               and row.get("force_order_corrected") is True]
    if len(matches) != 1:
        raise ValueError("Audit must identify exactly one corrected source UUID")
    row = matches[0]
    recorded = Path(row["reconstructed_force_constants_file"])
    # Campaign artifacts record paths relative to the project root.
    if not recorded.is_absolute():
        recorded = audit_path.parent.parent / recorded
    if recorded.resolve() != fc_path:
        raise ValueError("Audit force constants path does not match NPZ")
    digest = hashlib.sha256(fc_path.read_bytes()).hexdigest()
    if row.get("reconstructed_force_constants_sha256") != digest:
        raise ValueError("Audit force constants SHA256 missing or mismatched")
    with np.load(fc_path, allow_pickle=False) as data:
        return data["force_constants"].copy()


def _crystal_letter(spg: int) -> str:
    for (lo, hi), letter in _CRYSTAL_SYSTEMS.items():
        if lo <= spg <= hi:
            return letter
    return "a"


def compute_pearson_symbol(cell, positions, numbers) -> str | None:
    import spglib

    dataset = spglib.get_symmetry_dataset((cell, positions, numbers), symprec=PHONON_SYMPREC)
    if dataset is None:
        return None
    spg = dataset.number
    centering = dataset.international[0] if dataset.international else "P"
    natoms = len(dataset.std_types)
    return f"{_crystal_letter(spg)}{centering}{natoms}"


def extract_frequencies_from_workchain(
    pk: int,
    mesh: list[int] | None = None,
    threshold: float = DEFAULT_THRESHOLD_CM1,
    *,
    force_constants_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract frequencies, optionally using explicitly reconstructed force constants.

    An override does not modify stored AiiDA outputs. Callers must preserve
    the reconstruction provenance alongside the resulting report.

    Stored compact force constants (one row per primitive atom) are expanded
    to the full form via the workchain's phonopy_data, with the primitive
    rows verified to round-trip; the full-matrix symmetrization then
    enforces the acoustic sum rule. When expansion is not possible, direct
    assignment is used as a fallback and only centered lattices (where no
    direct assignment is possible) yield an error.
    """
    if mesh is None:
        mesh = DEFAULT_MESH

    from aiida.orm import load_node
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    wc = load_node(pk)
    validate_phonon_result(wc, force_constants_override)
    has_fc = False
    try:
        has_fc = wc.outputs.output_phonopy.output_force_constants is not None
    except Exception:
        pass
    if not has_fc:
        return {
            "error": f"PK {pk} has no force constants (exit_status={wc.exit_status})"
        }

    structure = wc.inputs.structure
    supercell_matrix = np.array(wc.inputs.supercell_matrix.get_list())
    fc = wc.outputs.output_phonopy.output_force_constants.get_array("force_constants")

    ase_atoms = structure.get_ase()
    unitcell = PhonopyAtoms(
        symbols=ase_atoms.get_chemical_symbols(),
        cell=ase_atoms.get_cell(),
        # Keep the site representatives used to index the force constants.
        scaled_positions=ase_atoms.get_scaled_positions(wrap=False),
    )

    ph = Phonopy(unitcell, supercell_matrix=supercell_matrix, factor=VaspToCm)
    if force_constants_override is not None:
        replacement = np.asarray(force_constants_override, dtype=float)
        n_supercell = len(ph.supercell)
        expected_shapes = {
            (n_supercell, n_supercell, 3, 3),
            (len(ph.primitive), n_supercell, 3, 3),
        }
        if (
            replacement.shape not in expected_shapes
            or not np.isfinite(replacement).all()
        ):
            raise ValueError(
                "Replacement force constants must be finite and match the primitive/supercell dimensions"
            )
        fc = replacement.copy()
    else:
        # Compact force constants store one row per primitive atom. Expand
        # them to the full form via the stored PhonopyData instance, which
        # knows the correct primitive: the full matrix is accepted
        # regardless of the primitive setting, and its symmetrization
        # enforces the acoustic sum rule, keeping the Gamma-point acoustic
        # branches at zero (direct compact assignment leaves residual sum
        # violations that leak into gamma_opt/n_imaginary). Expansion is
        # best-effort: when phonopy_data is unusable or disagrees with the
        # stored rows, fall back to the direct assignment whenever the row
        # count fits this primitive-less instance, and only error out for
        # centered lattices where no direct assignment is possible at all.
        n_supercell = len(ph.supercell)
        if fc.ndim == 4 and fc.shape[1] == n_supercell and fc.shape[0] != n_supercell:
            full_fc, p2s, exp_error = None, None, None
            try:
                phonon = wc.outputs.phonopy_data.get_phonopy_instance()
                phonon.produce_force_constants(calculate_full_force_constants=True)
                full_fc = np.asarray(phonon.force_constants, dtype=float)
                p2s = np.asarray(phonon.primitive.p2s_map)
            except Exception:
                full_fc = None
            if full_fc is not None:
                if (
                    full_fc.shape != (n_supercell, n_supercell, 3, 3)
                    or len(p2s) != fc.shape[0]
                ):
                    full_fc = None
                elif not np.allclose(full_fc[p2s], fc, atol=1e-8, rtol=0):
                    full_fc = None
                    exp_error = (
                        f"PK {pk}: expanded force constants disagree with "
                        "the stored primitive rows"
                    )
            if full_fc is not None:
                fc = full_fc
            elif fc.shape[0] not in (n_supercell, len(ph.primitive)):
                return {
                    "error": exp_error
                    or (
                        f"PK {pk}: compact force constants (shape {fc.shape}) "
                        "require a usable phonopy_data output to expand"
                    )
                }
    ph.force_constants = fc
    ph.symmetrize_force_constants()

    ph.run_mesh(list(mesh))
    mesh_data = ph.get_mesh_dict()
    all_freqs = np.array(mesh_data["frequencies"])
    qpoints = np.array(mesh_data["qpoints"])

    # Also compute Gamma-point (q=0,0,0) explicitly — may not be in the mesh
    try:
        ph.run_qpoints([[0.0, 0.0, 0.0]])
        gamma_data = ph.get_qpoints_dict()
        gamma_freqs = np.array(gamma_data["frequencies"])[0]  # shape (n_bands,)
    except Exception:
        gamma_freqs = None

    n_imag = int(np.sum(all_freqs < threshold))

    spg_info = None
    try:
        out_params = wc.outputs.output_phonopy.output_parameters.get_dict()
        spg_info = out_params.get("space_group", {})
    except Exception:
        pass

    return {
        "freqs_cm1": all_freqs,
        "qpoints": qpoints,
        "gamma_freqs_cm1": gamma_freqs,
        "n_imaginary": n_imag,
        "n_qpoints": int(all_freqs.shape[0]),
        "n_bands": int(all_freqs.shape[1]),
        "space_group": spg_info.get("number") if spg_info else None,
        "space_group_type": spg_info.get("type") if spg_info else None,
    }


def _phonon_thermo():
    try:
        from ab_initio_calculations.calculations import phonon_thermo
    except ModuleNotFoundError as exc:
        if exc.name != "ab_initio_calculations":
            raise
        raise ImportError(
            "Phonon thermodynamics requires Python 3.11+ and a local checkout of "
            "ab_initio_calculations. Run pip install /path/to/ab_initio_calculations "
            "'.[phonons]' from the dft-organizer repository."
        ) from exc
    return phonon_thermo


def integrate_frequencies(
    freqs_cm1: np.ndarray,
    t_max: int = 1000,
    t_step: int = 100,
    t_min: int = 0,
    method: str = "custom",
    t_eval: int = 300,
    threshold: float = DEFAULT_THRESHOLD_CM1,
) -> dict[str, Any]:
    """Integrate phonon thermodynamic properties from frequency array."""
    thermo = _phonon_thermo()

    n_qpoints = freqs_cm1.shape[0]
    n_imag = int(np.sum(freqs_cm1 < threshold))

    freqs_thz = freqs_cm1 / thermo.THZ_TO_CM1
    weights = np.ones(n_qpoints, dtype=int)

    if method == "phonopy":
        from phonopy.phonon.thermal_properties import ThermalProperties as PhTP

        mesh_obj = thermo._MockMesh(freqs_thz, weights)
        tp = PhTP(mesh_obj, pretend_real=True)
        tp.run(t_min=t_min, t_max=t_max, t_step=t_step)
        temps, fe, entropy, cv = tp.thermal_properties
        zpe = float(tp.zero_point_energy)
    elif method == "custom":
        eigs = (freqs_thz / thermo.Constants.VaspToTHz) ** 2
        tp = thermo.ThermalProperties(eigs, weights)
        tp.set_thermal_properties(t_step=t_step, t_max=t_max, t_min=t_min)
        arr = tp.get_thermal_properties()
        temps, fe, entropy, cv = arr[0], arr[1], arr[2], arr[3]
        zpe = float(tp.get_zero_point_energy())
    elif method == "ase":
        res = thermo._integrate_one_ase(freqs_thz, t_max, t_step, t_min)
        tp_arr = res["thermal_properties"]
        temps = tp_arr[:, 0]
        fe = tp_arr[:, 1]
        entropy = tp_arr[:, 2]
        cv = tp_arr[:, 3]
        zpe = res["zero_point_energy"]
    else:
        raise ValueError(f"Unknown method '{method}'. Valid: custom, phonopy, ase")

    if t_eval in list(temps):
        idx = list(temps).index(t_eval)
    else:
        idx = min(range(len(temps)), key=lambda i: abs(temps[i] - t_eval))

    return {
        "zpe_kjmol": zpe,
        "f_at_t_kjmol": float(fe[idx]),
        "s_at_t_jkmol": float(entropy[idx]),
        "cv_at_t_jkmol": float(cv[idx]),
        "n_imaginary": n_imag,
        "t_eval_actual": float(temps[idx]),
    }


def _find_remote_computer(node, visited=None) -> str | None:
    """Recursively find a non-local computer from a node's children."""
    if visited is None:
        visited = set()
    if node.pk in visited:
        return None
    visited.add(node.pk)
    for link in node.base.links.get_outgoing():
        n = link.node
        try:
            comp = n.computer
            if comp and comp.label not in ("local_machine", None):
                return comp.label
        except Exception:
            pass
        if link.link_type.name in ("CALL_CALC", "CALL_WORK"):
            r = _find_remote_computer(n, visited)
            if r:
                return r
    return None


def _get_reduced_formula(symbols: list[str], label: str | None = None) -> str:
    """Return chemical formula, preferring label-derived formula for consistency."""
    if label:
        # Extract formula from label like 'MgO/225 - phonons' or 'ZnO/186: Phonon frequencies [1]'
        import re

        m = re.match(r"^([A-Za-z0-9]+)/\d+", label)
        if m:
            return m.group(1)

    # Fallback: Hill notation from symbols
    from collections import Counter

    cnt = Counter(symbols)
    g = 0
    for v in cnt.values():
        g = math.gcd(g, v) if g else v
    if g > 1:
        cnt = {k: v // g for k, v in cnt.items()}

    elements = sorted(cnt.keys())
    if "C" in elements:
        ordered = ["C"]
        if "H" in elements:
            ordered.append("H")
        ordered += [e for e in elements if e not in ("C", "H")]
    else:
        ordered = elements

    return "".join(k if cnt[k] == 1 else f"{k}{cnt[k]}" for k in ordered)


def extract_gamma_freqs(
    freqs_cm1: np.ndarray,
    qpoints: np.ndarray | None = None,
    gamma_freqs_cm1: np.ndarray | None = None,
    threshold_cm1: float = 1.0,
) -> list[float]:
    """Extract optical mode frequencies at the Gamma point (q=0,0,0).

    Args:
        freqs_cm1: (n_q, n_bands) array in cm^-1 (mesh frequencies)
        qpoints: (n_q, 3) array of q-point coordinates, or None
            (if None, assume first q-point is Gamma — CRYSTAL case)
        gamma_freqs_cm1: (n_bands,) array of Gamma-point frequencies, or None
            (if provided, used directly — more accurate than searching mesh)
        threshold_cm1: frequencies below this (absolute) are treated as
            acoustic (zero) and excluded

    Returns: sorted list of optical frequencies at Gamma (cm^-1)
    """
    if gamma_freqs_cm1 is not None:
        gamma_freqs = gamma_freqs_cm1
    elif qpoints is not None:
        # Find q-point closest to (0,0,0)
        dists = np.sum(qpoints**2, axis=1)
        gamma_idx = int(np.argmin(dists))
        gamma_freqs = freqs_cm1[gamma_idx]
    else:
        gamma_freqs = freqs_cm1[0]

    # Keep only optical modes (|freq| > threshold)
    optical = sorted([float(f) for f in gamma_freqs if abs(f) > threshold_cm1])
    return optical


_MPDS_CACHE: dict[str, dict] = {}


def get_mpds_phonon_reference(formula: str, sgs: int | None = None) -> dict[str, Any]:
    """Query MPDS for experimental phonon frequencies (LO/TO).

    Returns dict with:
        lo_cm1: list of longitudinal optical frequencies (cm^-1)
        to_cm1: list of transverse optical frequencies (cm^-1);
            when MPDS has no transverse-attributed entries, filled from
            unmarked "optical phonon" frequencies (see fallback below)
        all_cm1: list of all phonon frequencies (cm^-1)
        unmarked_cm1: list of frequencies from entries without LO/TO
            attribution (e.g. "wavenumber of optical phonon"), (cm^-1)
        n_entries: number of MPDS entries

    Unit conversion to cm^-1: mm^-1 x10, meV x8.0655, eV x8065.544,
    THz x33.35641; cm^-1 values pass through. Frequencies outside
    [0, 4000] cm^-1 are discarded (electronic transitions mislabelled
    as phonons in MPDS).
    """
    cache_key = f"{formula}_{sgs}"
    if cache_key in _MPDS_CACHE:
        return _MPDS_CACHE[cache_key]

    import os

    if "MPDS_KEY" not in os.environ:
        _MPDS_CACHE[cache_key] = {
            "lo_cm1": [],
            "to_cm1": [],
            "all_cm1": [],
            "n_entries": 0,
        }
        return _MPDS_CACHE[cache_key]

    try:
        from mpds_client import MPDSDataRetrieval

        client = MPDSDataRetrieval()
        query = {"formulae": formula, "props": "phonons"}
        if sgs is not None:
            query["sgs"] = sgs
        results = client.get_data(query)
    except Exception as e:
        print(f"  MPDS query failed for {formula}: {e}")
        _MPDS_CACHE[cache_key] = {
            "lo_cm1": [],
            "to_cm1": [],
            "all_cm1": [],
            "n_entries": 0,
        }
        return _MPDS_CACHE[cache_key]

    lo_cm1 = []
    to_cm1 = []
    all_cm1 = []
    unmarked_cm1 = []

    for entry in results:
        # entry: [phase_id, formula, sgs, sample_id, property_name, unit, value]
        if len(entry) < 7:
            continue
        prop_name = str(entry[4]).lower()
        value = entry[6]
        unit = str(entry[5]).lower()

        try:
            val = float(value)
        except (TypeError, ValueError):
            continue

        # Unit conversion to cm^-1 (MPDS stores wavenumber in mm^-1)
        if "mm" in unit:
            val_cm1 = val * 10.0
        elif "cm" in unit:
            val_cm1 = val
        elif "mev" in unit:
            val_cm1 = val * _MEV_TO_CM1
        elif "ev" in unit:
            val_cm1 = val * _EV_TO_CM1
        elif "thz" in unit:
            val_cm1 = val * _THZ_TO_CM1
        else:
            val_cm1 = val

        # Sanity filter: phonon frequencies never exceed ~4000 cm^-1 even for
        # the lightest atoms; higher values are electronic transitions that
        # occasionally leak into MPDS "phonon" properties
        if val_cm1 < 0.0 or val_cm1 > _MAX_PHONON_CM1:
            continue

        all_cm1.append(val_cm1)
        if "longitudinal" in prop_name:
            lo_cm1.append(val_cm1)
        elif "transverse" in prop_name:
            to_cm1.append(val_cm1)
        elif "phonon" in prop_name:
            unmarked_cm1.append(val_cm1)

    # Fallback: entries without LO/TO attribution (e.g. "wavenumber of
    # optical phonon") approximate TO modes; use them to fill an empty TO list
    if not to_cm1 and unmarked_cm1:
        to_cm1 = unmarked_cm1

    result = {
        "lo_cm1": sorted(lo_cm1),
        "to_cm1": sorted(to_cm1),
        "all_cm1": sorted(all_cm1),
        "unmarked_cm1": sorted(unmarked_cm1),
        "n_entries": len(results),
    }
    _MPDS_CACHE[cache_key] = result
    return result


def _sgs_from_label(label: str | None) -> int | None:
    """Extract space-group number from a label like 'ZnO/186: Phonon frequencies [1]'."""
    if not label or "/" not in label:
        return None
    rest = label.split("/", 1)[1].strip()
    if not rest:
        return None
    token = rest.split()[0] if " " in rest else rest
    token = token.rstrip(":;,.")
    try:
        return int(token)
    except (TypeError, ValueError):
        return None


def _engine_from_process_type(process_type: str | None) -> str | None:
    lowered = (process_type or "").lower()
    for engine in ("crystal", "fleur", "abacus"):
        if engine in lowered:
            return engine
    return None


def _optimize_structure_flag(node: Any) -> bool | str | None:
    """Closest ``options.optimize_structure`` flag up the caller chain."""
    current = node
    visited = 0
    while current is not None and visited < 12:
        try:
            for link in current.base.links.get_incoming().all():
                if link.link_label == "workchain_options":
                    options = link.node.get_dict().get("options", {})
                    flag = options.get("optimize_structure")
                    if flag is not None:
                        return flag
        except Exception:
            pass
        current = getattr(current, "caller", None)
        visited += 1
    return None


def _selected_fleur_scf(structure: Any) -> tuple[Any, Any] | None:
    """Find a successful lattice optimizer that selected this exact SCF input."""
    from aiida.common.links import LinkType

    for link in structure.base.links.get_outgoing(link_type=LinkType.INPUT_WORK).all():
        scf = link.node
        if (
            link.link_label != "structure"
            or scf.process_type != "aiida.workflows:fleur.scf"
            or not scf.is_finished_ok
        ):
            continue
        evaluator = scf.caller
        optimizer = evaluator.caller if evaluator is not None else None
        if (
            optimizer is not None
            and optimizer.is_finished_ok
            and optimizer.process_type.startswith("aiida.workflows:reoptimize.")
            and optimizer.process_type.endswith("Optimizer")
            and _engine_from_process_type(optimizer.process_type) == "fleur"
            and "result_node_pk" in optimizer.outputs
            and optimizer.outputs.result_node_pk.value == scf.pk
        ):
            return optimizer, scf
    return None


def classify_geometry_provenance(pk: int, *, node: Any = None) -> dict[str, Any]:
    """Classify whether a phonon run used a geometry optimized by the same engine.

    A phonon row (PhonopyFleurWorkChain, PhonopyAbacusWorkChain or a
    CRYSTAL phonon CalcJobNode) is classified using its input structure's
    AiiDA provenance. The verdict covers the engine and optimization
    process. Basis and pseudopotential equivalence requires a separate check.

    - ``yes``: the structure was created by a same-engine optimization
      (CRYSTAL OPTGEOM calculation, ABACUS relax workchain, FLEUR
      lattice-search workchain) that finished successfully.
    - ``questionable``: the structure was optimized by a different engine,
      was built by a manual calcfunction (cell doubling, setting change),
      an optimization ran in the pipeline but the phonon structure is a
      provenance-less re-created copy, or the provenance could not be
      resolved at all -- the geometry exists but its correctness for
      this particular run cannot be vouched for.
    - ``no``: pristine structure with no creator -- no optimization of any
      kind preceded the phonon run.

    ``geometry_source`` carries the detailed evidence with the fine-grained
    kind first (same-engine optimization / other-engine optimization /
    manual transform / pristine / unresolved) plus structure and creator
    pks, labels, and the ``optimize_structure`` flag.

    Never raises: an unresolvable provenance yields ``"questionable"`` plus
    a reason in ``geometry_source`` so reporting is never interrupted.

    Returns ``{"geometry_optimized": verdict, "geometry_source": evidence}``.
    """
    result: dict[str, Any] = {
        "geometry_optimized": "questionable",
        "geometry_source": None,
    }
    if node is None:
        try:
            from aiida.orm import load_node

            node = load_node(pk)
        except Exception as exc:
            result["geometry_source"] = f"unresolved: pk {pk} could not be loaded: {exc}"
            return result

    engine = _engine_from_process_type(getattr(node, "process_type", None))

    structure = None
    try:
        structure = node.inputs.structure
    except Exception:
        pass

    creator = None
    try:
        creator = structure.creator
    except Exception:
        pass

    parts: list[str] = []
    if structure is not None:
        parts.append(f"structure pk={structure.pk}")
    else:
        result["geometry_source"] = "unresolved: no structure input found"
        return result

    if creator is None:
        if engine == "fleur" and structure is not None:
            try:
                selected = _selected_fleur_scf(structure)
                if selected is not None:
                    initial = selected[0].inputs.structure.get_ase()
                    final = structure.get_ase()
            except Exception:
                selected = None
            if selected is not None:
                optimizer, scf = selected
                unchanged = (
                    initial.get_chemical_symbols() == final.get_chemical_symbols()
                    and np.allclose(initial.cell, final.cell, rtol=0, atol=1e-8)
                    and np.allclose(initial.positions, final.positions, rtol=0, atol=1e-8)
                )
                verdict = "no" if unchanged else "yes"
                detail = "; starting geometry accepted unchanged" if unchanged else ""
                return {
                    "geometry_optimized": verdict,
                    "geometry_source": (
                        f"same-engine optimization: structure pk={structure.pk} "
                        f"was selected by FLEUR optimizer pk={optimizer.pk} "
                        f"via SCF pk={scf.pk}{detail}"
                    ),
                }
        opt_ran = _caller_called_optimization(node)
        if opt_ran is not None:
            parts.append(
                f"optimization step present ({opt_ran}) but the phonon "
                "structure has no provenance link to it (likely a re-created "
                "copy; compare cells manually)"
            )
            result["geometry_source"] = "unprovenanced copy: " + "; ".join(parts)
            return result
        flag = _optimize_structure_flag(node)
        if flag is False:
            parts.append("optimize_structure=False in workchain options")
        elif flag is not None:
            parts.insert(
                0, f"unresolved: optimize_structure={flag!r} but structure has no creator"
            )
            result["geometry_source"] = "; ".join(parts)
            return result
        result["geometry_optimized"] = "no"
        result["geometry_source"] = "pristine: " + "; ".join(parts)
        return result

    creator_type = getattr(creator, "process_type", None) or ""
    creator_label = getattr(creator, "label", "") or ""
    creator_engine = _engine_from_process_type(creator_type)
    parts.append(
        f"created by pk={creator.pk} '{creator_label}' "
        f"exit={getattr(creator, 'exit_status', None)}"
    )

    is_process = creator_type.startswith(("aiida.calculations:", "aiida.workflows:"))
    is_fleur_relax_output = (
        creator_type == "aiida_fleur.workflows.relax.create_relax_result_node"
    )
    if not (is_process or is_fleur_relax_output):
        result["geometry_source"] = "manual transform: " + "; ".join(parts)
        return result
    if creator_engine is None:
        result["geometry_source"] = (
            f"unresolved: unrecognized creator process type '{creator_type}'; "
            + "; ".join(parts)
        )
        return result

    optimizer = _chain_has_optimization(creator, creator_engine)
    if optimizer is None:
        result["geometry_source"] = (
            "unresolved: creator is not a geometry optimization; " + "; ".join(parts)
        )
        return result
    if optimizer is not creator:
        parts.append(f"optimization chain: pk={optimizer.pk} '{optimizer.process_type}'")
    optimizer_exit = getattr(optimizer, "exit_status", None)
    if getattr(creator, "exit_status", None) != 0 or optimizer_exit != 0:
        result["geometry_source"] = (
            "unresolved: optimization did not finish successfully "
            f"(optimizer exit={optimizer_exit}); " + "; ".join(parts)
        )
        return result

    if creator_engine == engine:
        result["geometry_optimized"] = "yes"
        result["geometry_source"] = "same-engine optimization: " + "; ".join(parts)
    else:
        parts.append(
            f"creator engine '{creator_engine}' differs from row engine '{engine}'"
        )
        result["geometry_source"] = "other-engine optimization: " + "; ".join(parts)
    return result


def get_phonon_workchain_summary(
    pk: int,
    mesh: list[int] | None = None,
    t_max: int = 1000,
    t_step: int = 100,
    t_min: int = 0,
    method: str = "custom",
    t_eval: int = 300,
    provider: str | None = None,
    machine_type: str | None = None,
    *,
    force_constants_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Get full phonon summary for a single PhonopyFleurWorkChain."""
    from aiida.orm import load_node

    wc = load_node(pk)
    validate_phonon_result(wc, force_constants_override)
    exit_status = wc.exit_status

    structure = wc.inputs.structure
    ase_atoms = structure.get_ase()

    import spglib as _spglib

    cell = np.array(ase_atoms.get_cell())
    positions = ase_atoms.get_scaled_positions(wrap=False)
    numbers = np.array(ase_atoms.get_atomic_numbers())
    symbols = ase_atoms.get_chemical_symbols()

    dataset = _spglib.get_symmetry_dataset((cell, positions, numbers), symprec=PHONON_SYMPREC)
    sg_spglib = dataset.number if dataset is not None else None
    sg_label = _sgs_from_label(wc.label)
    space_group = sg_spglib if sg_spglib is not None else sg_label
    pearson = compute_pearson_symbol(cell, positions, numbers) if dataset else None

    from ase.geometry import cell_to_cellpar as _cellpar

    cellpar = _cellpar(cell)

    from dft_organizer.pricing import resolve_provider_and_rate

    computer = _find_remote_computer(wc)

    duration = None
    if wc.ctime and wc.mtime:
        duration = round((wc.mtime - wc.ctime).total_seconds() / 3600, 4)

    cost = None
    currency = None
    if computer:
        try:
            prov, rate, curr = resolve_provider_and_rate(
                computer, provider=provider, machine_type=machine_type
            )
            if curr is not None:
                currency = curr
            if rate is not None:
                if duration is not None and not (
                    isinstance(duration, float) and math.isnan(duration)
                ):
                    cost = round(duration * rate, 2)
        except Exception:
            pass

    summary: dict[str, Any] = {
        "pk": pk,
        "label": wc.label,
        "exit_status": exit_status,
        "calc_date": wc.ctime.strftime("%Y-%m-%d %H:%M:%S") if wc.ctime else None,
        "computer": computer,
        "duration": duration,
        "cost": cost,
        "currency": currency,
        "chemical_formula": _get_reduced_formula(symbols, label=wc.label),
        "space_group": space_group,
        "label_space_group": sg_label,
        "space_group_symprec": PHONON_SYMPREC if sg_spglib else None,
        "pearson": pearson,
        "a": round(cellpar[0], 6),
        "b": round(cellpar[1], 6),
        "c": round(cellpar[2], 6),
        "alpha": round(cellpar[3], 6),
        "beta": round(cellpar[4], 6),
        "gamma": round(cellpar[5], 6),
    }

    outputs = getattr(wc.outputs, "output_phonopy", None)
    creator = getattr(getattr(outputs, "output_force_constants", None), "creator", None)
    if creator is not None:
        summary["phonopy_uuid"] = str(creator.uuid)
    summary.update(classify_geometry_provenance(pk, node=wc))

    freq_data = extract_frequencies_from_workchain(
        pk, mesh=mesh, force_constants_override=force_constants_override
    )
    if "error" in freq_data:
        summary["error"] = freq_data["error"]
        summary["n_imaginary"] = None
        summary["n_qpoints"] = None
        summary["n_bands"] = None
        summary["zpe_kjmol"] = None
        summary["f_at_t_kjmol"] = None
        summary["s_at_t_jkmol"] = None
        summary["cv_at_t_jkmol"] = None
        summary["t_eval"] = t_eval
        return summary

    summary["n_imaginary"] = freq_data["n_imaginary"]
    summary["n_qpoints"] = freq_data["n_qpoints"]
    summary["n_bands"] = freq_data["n_bands"]

    thermo = integrate_frequencies(
        freq_data["freqs_cm1"],
        t_max=t_max,
        t_step=t_step,
        t_min=t_min,
        method=method,
        t_eval=t_eval,
    )
    summary["zpe_kjmol"] = thermo["zpe_kjmol"]
    summary["f_at_t_kjmol"] = thermo["f_at_t_kjmol"]
    summary["s_at_t_jkmol"] = thermo["s_at_t_jkmol"]
    summary["cv_at_t_jkmol"] = thermo["cv_at_t_jkmol"]
    summary["t_eval"] = t_eval

    # Gamma-point optical frequencies
    gamma_opt = extract_gamma_freqs(
        freq_data["freqs_cm1"],
        qpoints=freq_data.get("qpoints"),
        gamma_freqs_cm1=freq_data.get("gamma_freqs_cm1"),
    )
    for i in range(12):
        summary[f"gamma_opt_{i + 1}_cm1"] = (
            round(gamma_opt[i], 2) if i < len(gamma_opt) else None
        )
    summary["gamma_n_optical"] = len(gamma_opt)

    # MPDS experimental reference
    mpds_ref = get_mpds_phonon_reference(
        _get_reduced_formula(symbols, label=wc.label), space_group
    )
    summary["mpds_lo_cm1"] = ", ".join(f"{v:.1f}" for v in mpds_ref["lo_cm1"]) or None
    summary["mpds_to_cm1"] = ", ".join(f"{v:.1f}" for v in mpds_ref["to_cm1"]) or None
    summary["mpds_n_entries"] = mpds_ref["n_entries"]

    return summary


def extract_frequencies_from_crystal_calc(pk: int) -> dict[str, Any]:
    """Extract phonon frequencies from a CRYSTAL phonon CalcJobNode.

    Parses the MODES block from the retrieved OUTPUT file and groups
    frequencies into q-points by detecting branch_index resets
    (each q-point starts with branch_index=1).

    Returns dict with freqs_cm1, n_imaginary, n_qpoints, n_bands.
    """
    from aiida.orm import load_node
    from dft_organizer.crystal_parser import parse_phonon_from_output

    calc = load_node(pk)
    retrieved = calc.outputs.retrieved
    output_text = retrieved.base.repository.get_object_content("OUTPUT")
    if not output_text:
        return {"error": f"PK {pk}: no OUTPUT in retrieved"}

    parsed = parse_phonon_from_output(output_text)
    if not parsed or not parsed.get("has_phonons"):
        return {"error": f"PK {pk}: no phonon frequencies in OUTPUT"}

    details = parsed.get("details", [])
    if not details:
        return {"error": f"PK {pk}: empty phonon details"}

    # Group details into q-points by branch_index reset
    qpoints_freqs = []
    current_q = []
    for d in details:
        if d["branch_index"] == 1 and current_q:
            qpoints_freqs.append(current_q)
            current_q = []
        current_q.append(d["frequency_thz"])
    if current_q:
        qpoints_freqs.append(current_q)

    if not qpoints_freqs:
        return {"error": f"PK {pk}: could not group frequencies into q-points"}

    freqs_thz_arr = np.array(qpoints_freqs)
    # Convert THz → cm⁻¹
    freqs_cm1 = freqs_thz_arr * _phonon_thermo().THZ_TO_CM1

    n_imag = int(np.sum(freqs_cm1 < DEFAULT_THRESHOLD_CM1))

    return {
        "freqs_cm1": freqs_cm1,
        "n_imaginary": n_imag,
        "n_qpoints": int(freqs_cm1.shape[0]),
        "n_bands": int(freqs_cm1.shape[1]),
    }


def get_crystal_phonon_summary(
    pk: int,
    t_max: int = 1000,
    t_step: int = 100,
    t_min: int = 0,
    method: str = "custom",
    t_eval: int = 300,
    provider: str | None = None,
    machine_type: str | None = None,
) -> dict[str, Any]:
    """Get full phonon summary for a CRYSTAL phonon CalcJobNode."""
    from aiida.orm import load_node

    calc = load_node(pk)
    exit_status = calc.exit_status

    # Structure from inputs
    structure = calc.inputs["structure"]
    ase_atoms = structure.get_ase()

    import spglib as _spglib

    cell = np.array(ase_atoms.get_cell())
    positions = ase_atoms.get_scaled_positions(wrap=False)
    numbers = np.array(ase_atoms.get_atomic_numbers())
    symbols = ase_atoms.get_chemical_symbols()

    dataset = _spglib.get_symmetry_dataset((cell, positions, numbers), symprec=PHONON_SYMPREC)
    sg_spglib = dataset.number if dataset is not None else None

    sg_label = _sgs_from_label(calc.label)
    space_group = sg_spglib if sg_spglib is not None else sg_label
    pearson = compute_pearson_symbol(cell, positions, numbers) if dataset else None

    from ase.geometry import cell_to_cellpar as _cellpar

    cellpar = _cellpar(cell)

    from dft_organizer.pricing import resolve_provider_and_rate

    computer = None
    try:
        computer = calc.computer.label
    except Exception:
        pass

    duration = None
    if calc.ctime and calc.mtime:
        duration = round((calc.mtime - calc.ctime).total_seconds() / 3600, 4)

    cost = None
    currency = None
    if computer:
        try:
            prov, rate, curr = resolve_provider_and_rate(
                computer, provider=provider, machine_type=machine_type
            )
            if curr is not None:
                currency = curr
            if rate is not None:
                if duration is not None and not (
                    isinstance(duration, float) and math.isnan(duration)
                ):
                    cost = round(duration * rate, 2)
        except Exception:
            pass

    summary: dict[str, Any] = {
        "pk": pk,
        "label": calc.label,
        "engine": "crystal",
        "exit_status": exit_status,
        "calc_date": calc.ctime.strftime("%Y-%m-%d %H:%M:%S") if calc.ctime else None,
        "computer": computer,
        "duration": duration,
        "cost": cost,
        "currency": currency,
        "chemical_formula": _get_reduced_formula(symbols, label=calc.label),
        "space_group": space_group,
        "label_space_group": sg_label,
        "space_group_symprec": PHONON_SYMPREC if sg_spglib else None,
        "pearson": pearson,
        "a": round(cellpar[0], 6),
        "b": round(cellpar[1], 6),
        "c": round(cellpar[2], 6),
        "alpha": round(cellpar[3], 6),
        "beta": round(cellpar[4], 6),
        "gamma": round(cellpar[5], 6),
    }

    summary.update(classify_geometry_provenance(pk, node=calc))

    freq_data = extract_frequencies_from_crystal_calc(pk)
    if "error" in freq_data:
        summary["error"] = freq_data["error"]
        summary["n_imaginary"] = None
        summary["n_qpoints"] = None
        summary["n_bands"] = None
        summary["zpe_kjmol"] = None
        summary["f_at_t_kjmol"] = None
        summary["s_at_t_jkmol"] = None
        summary["cv_at_t_jkmol"] = None
        summary["t_eval"] = None
        for i in range(12):
            summary[f"gamma_opt_{i + 1}_cm1"] = None
        summary["gamma_n_optical"] = None
        summary["mpds_lo_cm1"] = None
        summary["mpds_to_cm1"] = None
        summary["mpds_n_entries"] = 0
        return summary

    # CRYSTAL SCELPHONO = Gamma-point only, thermodynamics not meaningful
    summary["n_imaginary"] = freq_data["n_imaginary"]
    summary["n_qpoints"] = freq_data["n_qpoints"]
    summary["n_bands"] = freq_data["n_bands"]
    summary["zpe_kjmol"] = None
    summary["f_at_t_kjmol"] = None
    summary["s_at_t_jkmol"] = None
    summary["cv_at_t_jkmol"] = None
    summary["t_eval"] = None

    # Gamma-point optical frequencies (CRYSTAL is already Gamma-only)
    gamma_opt = extract_gamma_freqs(freq_data["freqs_cm1"], qpoints=None)
    for i in range(12):
        summary[f"gamma_opt_{i + 1}_cm1"] = (
            round(gamma_opt[i], 2) if i < len(gamma_opt) else None
        )
    summary["gamma_n_optical"] = len(gamma_opt)

    # MPDS experimental reference
    mpds_ref = get_mpds_phonon_reference(
        _get_reduced_formula(symbols, label=calc.label), space_group
    )
    summary["mpds_lo_cm1"] = ", ".join(f"{v:.1f}" for v in mpds_ref["lo_cm1"]) or None
    summary["mpds_to_cm1"] = ", ".join(f"{v:.1f}" for v in mpds_ref["to_cm1"]) or None
    summary["mpds_n_entries"] = mpds_ref["n_entries"]

    return summary


def _has_crystal_optgeom_label(node: Any) -> bool:
    label = (getattr(node, "label", None) or "").lower()
    return "geometry optimi" in label or "optgeom" in label


def _is_geometry_optimization(node: Any) -> bool:
    process_type = (getattr(node, "process_type", None) or "").lower()
    if process_type.startswith("aiida.workflows:"):
        # FLEUR SCF lattice searches use the reoptimize entry points.
        return any(marker in process_type for marker in ("relax", "optimi", "reoptimize"))
    if process_type.startswith("aiida.calculations:") and "crystal" in process_type:
        try:
            geometry = node.inputs.parameters.get_dict().get("geometry", {})
        except (AttributeError, TypeError, ValueError):
            geometry = None
        if isinstance(geometry, dict):
            return "optimise" in geometry
        # Older or malformed nodes may only have the run type in their label.
        return _has_crystal_optgeom_label(node)
    return False


def _chain_has_optimization(start: Any, engine: str, max_levels: int = 4) -> Any:
    """Find a same-engine optimization in the creator's caller chain."""
    current = start
    for _ in range(max_levels):
        if current is None:
            break
        process_type = getattr(current, "process_type", None) or ""
        if (
            _engine_from_process_type(process_type) == engine
            and _is_geometry_optimization(current)
        ):
            return current
        # A WorkChain that directly created a structure needs its own
        # optimization evidence. A CalcJob can inherit it from its caller.
        if current is start and process_type.startswith("aiida.workflows:"):
            break
        current = getattr(current, "caller", None)
    return None


def _caller_called_optimization(node: Any, max_levels: int = 4) -> str | None:
    """Describe an optimization workchain called by the node's callers."""
    current = node
    visited = 0
    while current is not None and visited < max_levels:
        try:
            children = list(current.called)
        except Exception:
            children = []
        for child in children:
            # A labeled CRYSTAL wrapper is evidence that the stage was called.
            # It does not establish that the phonon input came from that stage.
            is_crystal_optgeom_stage = (
                getattr(child, "process_type", None) == "aiida.workflows:crystal_dft.base"
                and _has_crystal_optgeom_label(child)
            )
            if _is_geometry_optimization(child) or is_crystal_optgeom_stage:
                return (
                    f"caller pk={getattr(current, 'pk', '?')} ran "
                    f"pk={getattr(child, 'pk', '?')} "
                    f"'{getattr(child, 'process_type', '')}' "
                    f"('{getattr(child, 'label', '')}')"
                )
        current = getattr(current, "caller", None)
        visited += 1
    return None


def scan_phonon_workchains(
    from_date: str | None = None,
    to_date: str | None = None,
    skip_errors: bool = False,
    mesh: list[int] | None = None,
    t_max: int = 1000,
    t_step: int = 100,
    t_min: int = 0,
    method: str = "custom",
    t_eval: int = 300,
    provider: str | None = None,
    machine_type: str | None = None,
) -> list[dict[str, Any]]:
    """Scan AiiDA for phonon calculations (FLEUR WorkChains + CRYSTAL CalcJobs)."""
    from datetime import datetime, timedelta

    from aiida.orm import QueryBuilder, WorkChainNode, CalcJobNode

    date_filter: dict[str, Any] = {}
    if from_date:
        date_filter[">="] = datetime.strptime(from_date, "%Y-%m-%d")
    if to_date:
        date_filter["<"] = datetime.strptime(to_date, "%Y-%m-%d") + timedelta(days=1)

    # --- FLEUR: PhonopyFleurWorkChain ---
    fleur_filters: dict[str, Any] = {"process_type": {"like": "%phonopy.fleur%"}}
    if date_filter:
        fleur_filters["ctime"] = date_filter

    print("Querying AiiDA for PhonopyFleurWorkChain nodes...")
    qb = QueryBuilder()
    qb.append(
        WorkChainNode,
        filters=fleur_filters,
        project=["id", "label", "attributes", "ctime", "mtime"],
    )
    fleur_rows = list(qb.iterall())
    print(f"Found {len(fleur_rows)} FLEUR phonon WorkChains.")

    # --- ABACUS: PhonopyAbacusWorkChain ---
    abacus_filters: dict[str, Any] = {"process_type": {"like": "%phonopy.abacus%"}}
    if date_filter:
        abacus_filters["ctime"] = date_filter

    print("Querying AiiDA for PhonopyAbacusWorkChain nodes...")
    qb_abacus = QueryBuilder()
    qb_abacus.append(
        WorkChainNode,
        filters=abacus_filters,
        project=["id", "label", "attributes", "ctime", "mtime"],
    )
    abacus_rows = list(qb_abacus.iterall())
    print(f"Found {len(abacus_rows)} ABACUS phonon WorkChains.")

    # --- CRYSTAL: CalcJobNode with "phonon" in label ---
    crystal_filters: dict[str, Any] = {
        "process_type": {"like": "%crystal%"},
    }
    if date_filter:
        crystal_filters["ctime"] = date_filter

    print("Querying AiiDA for CRYSTAL phonon CalcJobs...")
    qb2 = QueryBuilder()
    qb2.append(
        CalcJobNode,
        filters=crystal_filters,
        project=["id", "label", "attributes", "ctime", "mtime"],
    )
    crystal_rows = [r for r in qb2.iterall() if r[1] and "phonon" in r[1].lower()]
    print(f"Found {len(crystal_rows)} CRYSTAL phonon CalcJobs.")

    # Filter by exit_status
    if skip_errors:
        fleur_rows = [r for r in fleur_rows if r[2] and r[2].get("exit_status") == 0]
        abacus_rows = [r for r in abacus_rows if r[2] and r[2].get("exit_status") == 0]
        crystal_rows = [
            r for r in crystal_rows if r[2] and r[2].get("exit_status") == 0
        ]
        print(
            f"After skip_errors: {len(fleur_rows)} FLEUR, {len(abacus_rows)} ABACUS, "
            f"{len(crystal_rows)} CRYSTAL."
        )

    summary_store = []

    # Process FLEUR
    done = 0
    for pk, label, attrs, ctime, mtime in fleur_rows:
        try:
            summary = get_phonon_workchain_summary(
                pk,
                mesh=mesh,
                t_max=t_max,
                t_step=t_step,
                t_min=t_min,
                method=method,
                t_eval=t_eval,
                provider=provider,
                machine_type=machine_type,
            )
            summary["engine"] = "fleur"
            summary_store.append(summary)
        except Exception as e:
            summary_store.append(
                {
                    "pk": pk,
                    "label": label,
                    "engine": "fleur",
                    "exit_status": attrs.get("exit_status") if attrs else None,
                    "error": str(e),
                }
            )
        done += 1
        if done % 5 == 0 or done == len(fleur_rows):
            print(f"  FLEUR: {done}/{len(fleur_rows)}")

    # Process ABACUS
    done = 0
    for pk, label, attrs, ctime, mtime in abacus_rows:
        try:
            summary = get_phonon_workchain_summary(
                pk,
                mesh=mesh,
                t_max=t_max,
                t_step=t_step,
                t_min=t_min,
                method=method,
                t_eval=t_eval,
                provider=provider,
                machine_type=machine_type,
            )
            summary["engine"] = "abacus"
            summary_store.append(summary)
        except Exception as e:
            summary_store.append(
                {
                    "pk": pk,
                    "label": label,
                    "engine": "abacus",
                    "exit_status": attrs.get("exit_status") if attrs else None,
                    "error": str(e),
                }
            )
        done += 1
        if done % 5 == 0 or done == len(abacus_rows):
            print(f"  ABACUS: {done}/{len(abacus_rows)}")

    # Process CRYSTAL
    done = 0
    for pk, label, attrs, ctime, mtime in crystal_rows:
        try:
            summary = get_crystal_phonon_summary(
                pk,
                t_max=t_max,
                t_step=t_step,
                t_min=t_min,
                method=method,
                t_eval=t_eval,
                provider=provider,
                machine_type=machine_type,
            )
            summary_store.append(summary)
        except Exception as e:
            summary_store.append(
                {
                    "pk": pk,
                    "label": label,
                    "engine": "crystal",
                    "exit_status": attrs.get("exit_status") if attrs else None,
                    "error": str(e),
                }
            )
        done += 1
        if done % 5 == 0 or done == len(crystal_rows):
            print(f"  CRYSTAL: {done}/{len(crystal_rows)}")

    return summary_store
