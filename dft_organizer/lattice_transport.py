"""Read phono3py conductivity tensors without loading an AiiDA profile."""

from datetime import datetime
import numpy as np
import yaml
from ase import Atoms
from ase.data import atomic_masses, atomic_numbers
from .ase_utils import get_formula

KEY = "lattice_thermal_conductivity_w_mk"


def kappa_summary(path):
    row = dict(
        output_path=str(path),
        source="phono3py",
        engine=None,
        calc_type="transport",
        calc_date=datetime.fromtimestamp(path.stat().st_mtime).strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
    )
    try:
        import h5py

        with h5py.File(path) as h:
            temperatures = np.asarray(h["temperature"], dtype=float)
            tensors = np.asarray(h["kappa"], dtype=float)
        if (
            temperatures.ndim != 1
            or not len(temperatures)
            or tensors.shape != (len(temperatures), 6)
            or not np.isfinite(temperatures).all()
            or (temperatures < 0).any()
            or len(np.unique(temperatures)) != len(temperatures)
        ):
            raise ValueError("Invalid phono3py temperature or kappa shape")
        points = []
        for t, values in zip(temperatures, tensors):
            if not np.isfinite(values).all():
                continue
            xx, yy, zz, yz, xz, xy = map(float, values)
            points.append(
                dict(
                    source_file=path.name,
                    property=KEY,
                    temperature_k=float(t),
                    xx=xx,
                    yy=yy,
                    zz=zz,
                    yz=yz,
                    zy=yz,
                    xz=xz,
                    zx=xz,
                    xy=xy,
                    yx=xy,
                    trace_mean=(xx + yy + zz) / 3,
                )
            )
        if not points:
            raise ValueError("No finite conductivity tensor")
        selected = next((x for x in points if x["temperature_k"] == 300), points[0])
        row.update(
            transport_details=points,
            temperature_k=selected["temperature_k"],
            exit_status=0,
        )
        row[KEY] = selected["trace_mean"]
        if len(points) != len(temperatures):
            row["transport_warning"] = "Nonfinite kappa tensors omitted"
    except Exception as exc:
        row.update(exit_status=1, exit_message=f"phono3py: {exc}")
        return row
    for name in ("phono3py.yaml", "phono3py_params.yaml"):
        meta = path.with_name(name)
        if not meta.is_file():
            continue
        try:
            sites = yaml.safe_load(meta.read_text())["unit_cell"]["points"]
            if any(
                abs(
                    atomic_masses[atomic_numbers[s["symbol"]]]
                    - s.get("mass", atomic_masses[atomic_numbers[s["symbol"]]])
                )
                > 2
                for s in sites
            ):
                raise ValueError("Inconsistent site symbols and masses")
            row["chemical_formula"] = get_formula(Atoms([s["symbol"] for s in sites]))
        except Exception as exc:
            row["structure_error"] = str(exc)
        break
    return row
