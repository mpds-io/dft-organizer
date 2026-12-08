"""Build a combined three-engine phonon table for the campaign compounds.

Scans AiiDA for FLEUR, ABACUS and CRYSTAL phonon results, keeps only the
allowlisted compounds, and writes phonon_summary_<timestamp>.csv/json via
the standard reporting pipeline. The CSV keeps one result per formula and
engine. The JSON includes all selected runs.

The YAlO3/62 ABACUS baseline (campaign pk 137662) predates the force-order
fix. If that node is selected, supply the replacement matrix via --yalo3-fc
and its audit via --yalo3-audit. The audit must contain one corrected entry
binding the source UUID, NPZ path and SHA-256 checksum. Regenerate older
audits without a checksum from the archived force calculations.

The MgO/225 ABACUS reference (campaign pk 141508) uses a full replacement
matrix generated from its stored PhonopyData. The CaTiO3/62 FLEUR reference
(campaign pks 136166/136167) is assembled separately from the manual October
force set. These special cases are identified by UUID in the active profile.

Usage:
    python scripts/build_phonon_table_all_engines.py \
        [--output-dir PATH] [--yalo3-fc PATH] [--yalo3-audit PATH]

Input:
    AiiDA database (active profile) and, when the YAlO3 baseline is in
    range, the corrected force constants NPZ and audit JSON.

Output:
    phonon_summary_<timestamp>.csv and phonon_summary_<timestamp>.json
    in the output directory.
"""

import argparse
from pathlib import Path

import numpy as np

COMPOUNDS = [
    "GaP",
    "InSb",
    "LaAlO3",
    "YAlO3",
    "Al2O3",
    "MgAl2O4",
    "CaTiO3",
    "NaCl",
    "BN",
    "ZnS",
    "GaAs",
    "SiC",
    "ZnO",
    "SrTiO3",
    "BaTiO3",
    "KNbO3",
    "Cu2O",
    "MgO",
]
FROM_DATE = "2026-08-01"
YALO3_UUID = "500a10b7-9019-4bf3-be17-9ca1d2a56b20"
MGO_UUID = "fc172580-d5ee-4112-9328-a390b48b5814"
CATIO3_PHONOPY_UUID = "bf981902-b1b1-4cba-ac37-5dffdb74ecfe"
CATIO3_FC_UUID = "e1a1f2a0-b654-4966-897f-18da11e11709"


def manual_catio3_fleur_row(phonopy_data, fc_node, t_max, t_step, t_min, method, t_eval):
    """Summary row for the manual October FLEUR CaTiO3/62 force set."""
    from ase.geometry import cell_to_cellpar
    from phonopy import Phonopy

    from dft_organizer.phonon_utils import (
        DEFAULT_MESH,
        DEFAULT_THRESHOLD_CM1,
        VaspToCm,
        compute_pearson_symbol,
        extract_gamma_freqs,
        get_mpds_phonon_reference,
        integrate_frequencies,
    )

    inst = phonopy_data.get_phonopy_instance()
    inst.produce_force_constants()
    unitcell = inst.unitcell

    ph = Phonopy(
        unitcell,
        supercell_matrix=inst.supercell_matrix,
        factor=VaspToCm,
    )
    ph.force_constants = inst.force_constants
    ph.symmetrize_force_constants()
    ph.run_mesh(DEFAULT_MESH)
    mesh_data = ph.get_mesh_dict()
    freqs = np.array(mesh_data["frequencies"])
    qpoints = np.array(mesh_data["qpoints"])
    ph.run_qpoints([[0.0, 0.0, 0.0]])
    gamma_freqs = np.array(ph.get_qpoints_dict()["frequencies"])[0]

    cell = np.array(unitcell.cell)
    positions = np.array(unitcell.scaled_positions)
    numbers = np.array(unitcell.numbers)
    cellpar = cell_to_cellpar(cell)
    duration = None
    if fc_node.ctime and fc_node.mtime:
        duration = round((fc_node.mtime - fc_node.ctime).total_seconds() / 3600, 4)

    summary = {
        "pk": fc_node.pk,
        "label": fc_node.label,
        "engine": "fleur",
        "exit_status": getattr(fc_node, "exit_status", None),
        "calc_date": fc_node.ctime.strftime("%Y-%m-%d %H:%M:%S"),
        "duration": duration,
        "chemical_formula": "CaTiO3",
        "space_group": 62,
        "pearson": compute_pearson_symbol(cell, positions, numbers),
        "n_imaginary": int(np.sum(freqs < DEFAULT_THRESHOLD_CM1)),
        "n_qpoints": int(freqs.shape[0]),
        "n_bands": int(freqs.shape[1]),
        "a": round(float(cellpar[0]), 6),
        "b": round(float(cellpar[1]), 6),
        "c": round(float(cellpar[2]), 6),
        "alpha": round(float(cellpar[3]), 6),
        "beta": round(float(cellpar[4]), 6),
        "gamma": round(float(cellpar[5]), 6),
    }

    thermo = integrate_frequencies(
        freqs,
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

    gamma_opt = extract_gamma_freqs(freqs, qpoints=qpoints, gamma_freqs_cm1=gamma_freqs)
    for i in range(12):
        summary[f"gamma_opt_{i + 1}_cm1"] = (
            round(gamma_opt[i], 2) if i < len(gamma_opt) else None
        )
    summary["gamma_n_optical"] = len(gamma_opt)

    mpds = get_mpds_phonon_reference("CaTiO3", 62)
    summary["mpds_lo_cm1"] = ", ".join(f"{v:.1f}" for v in mpds["lo_cm1"]) or None
    summary["mpds_to_cm1"] = ", ".join(f"{v:.1f}" for v in mpds["to_cm1"]) or None
    summary["mpds_n_entries"] = mpds["n_entries"]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    parser.add_argument(
        "--yalo3-fc",
        type=Path,
        help="corrected YAlO3 force constants npz from the campaign audit",
    )
    parser.add_argument(
        "--yalo3-audit",
        type=Path,
        help="force order audit JSON recorded in the provenance columns",
    )
    args = parser.parse_args()

    from aiida import load_profile
    from aiida.common.exceptions import NotExistent
    from aiida.orm import load_node

    from dft_organizer.aiida.reporting import save_aiida_phonon_reports
    from dft_organizer.phonon_utils import (
        get_phonon_workchain_summary,
        load_audited_force_constants,
        scan_phonon_workchains,
    )

    load_profile()
    try:
        yalo3 = load_node(YALO3_UUID)
    except NotExistent:
        yalo3 = None

    store = scan_phonon_workchains(from_date=FROM_DATE, skip_errors=True)
    scanned_pks = {row.get("pk") for row in store}
    before = len(store)
    store = [row for row in store if row.get("chemical_formula") in COMPOUNDS]
    print(f"allowlist: {before} -> {len(store)} rows")

    if yalo3 is not None and yalo3.pk in scanned_pks:
        yalo3_pk = yalo3.pk
        if args.yalo3_fc is None or not args.yalo3_fc.is_file():
            raise SystemExit(
                f"YAlO3 pk {yalo3_pk} needs the corrected force constants: "
                "pass --yalo3-fc <npz>"
            )
        if args.yalo3_audit is None:
            raise SystemExit("Corrected force constants require --yalo3-audit")

        fc = load_audited_force_constants(yalo3, args.yalo3_fc, args.yalo3_audit)
        summary = get_phonon_workchain_summary(yalo3_pk, force_constants_override=fc)
        summary["engine"] = "abacus"
        summary["force_order_corrected"] = True
        summary["force_order_audit"] = str(args.yalo3_audit)
        summary["force_constants_source"] = str(args.yalo3_fc)
        store = [row for row in store if row.get("pk") != yalo3_pk]
        store.append(summary)
        print(f"YAlO3 pk {yalo3_pk}: rebuilt with corrected force constants")

    try:
        mgo = load_node(MGO_UUID)
    except NotExistent:
        mgo = None
    if mgo is not None and mgo.pk in scanned_pks:
        store = [row for row in store if row.get("pk") != mgo.pk]
        inst = mgo.outputs.phonopy_data.get_phonopy_instance()
        inst.produce_force_constants(calculate_full_force_constants=True)
        summary = get_phonon_workchain_summary(
            mgo.pk, force_constants_override=inst.force_constants
        )
        summary["engine"] = "abacus"
        summary["force_order_corrected"] = False
        summary["force_constants_source"] = "stored compact FC expanded to full form"
        store.append(summary)
        print(f"MgO pk {mgo.pk}: rebuilt from compact force constants")

    try:
        catio3_data = load_node(CATIO3_PHONOPY_UUID)
        catio3_fc = load_node(CATIO3_FC_UUID)
    except NotExistent:
        print("CaTiO3 manual FLEUR reference is absent from this profile.")
    else:
        store.append(
            manual_catio3_fleur_row(
                catio3_data,
                catio3_fc,
                t_max=1000,
                t_step=100,
                t_min=0,
                method="custom",
                t_eval=300,
            )
        )
        print(f"CaTiO3 manual FLEUR reference pk {catio3_fc.pk}: added")

    for row in store:
        if row.get("engine") == "abacus":
            row.setdefault("force_order_corrected", False)
            row.setdefault("force_order_audit", None)
            row.setdefault("force_constants_source", None)

    if not store:
        print("Nothing to save.")
        return 1
    save_aiida_phonon_reports(store, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
