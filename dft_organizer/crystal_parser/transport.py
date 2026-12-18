"""CRYSTAL BoltzTra tensors, in the units printed in the DAT headers."""

import math
import re

# Output column, number of leading fields, number of tensor components.
SCHEMA = {
    "SEEBECK.DAT": ("seebeck_coefficient_uvk", 3, 9),
    "KAPPA.DAT": ("electronic_thermal_conductivity_w_mk", 3, 6),
    "SIGMA.DAT": ("electrical_conductivity_s_m", 3, 6),
    "SIGMAS.DAT": ("sigma_seebeck_a_mk", 3, 6),
    "POWER.DAT": ("power_factor_w_mk2", 2, 9),
    "TDF.DAT": ("tdf", 1, 6),
}
TRANSPORT_FILES = set(SCHEMA)


def points(path):
    key, offset, width = SCHEMA[path.name]
    channel = "unspecified"
    with path.open() as stream:
        for line in stream:
            line = line.strip()
            if line.startswith("#"):
                match = re.search(r"\[(Alpha|Beta)\b", line, re.I)
                if match:
                    channel = match[1].lower()
                continue
            fields = line.split()
            if len(fields) != offset + width:
                continue
            try:
                values = [float(f.replace("D", "E")) for f in fields]
            except ValueError:
                continue
            if not all(map(math.isfinite, values)):
                continue
            tensor = values[offset:]
            row = dict(property=key, channel=channel, source_file=path.name)
            if width == 6:
                xx, xy, xz, yy, yz, zz = tensor
                tensor = [xx, xy, xz, xy, yy, yz, xz, yz, zz]
            scale = 1e6 if key == "seebeck_coefficient_uvk" else 1.0
            row.update(
                {
                    label: x * scale
                    for label, x in zip(
                        ("xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz"), tensor
                    )
                }
            )
            row["trace_mean"] = (row["xx"] + row["yy"] + row["zz"]) / 3
            if offset == 1:
                row["energy_ev"] = values[0]
            else:
                row.update(mu_ev=values[0], temperature_k=values[1])
                if offset == 3:
                    row["carriers"] = values[2]
            yield row


def transport_summary(folder):
    """Select one shared (mu,T) for the summary, retaining the entire grid."""
    result = {}
    details = []
    issues = []
    point = None
    for name, (key, _, _) in SCHEMA.items():
        path = folder / name
        if not path.is_file():
            continue
        try:
            rows = list(points(path))
        except (OSError, UnicodeError) as exc:
            issues.append(f"{name}: {exc}")
            continue
        if not rows:
            issues.append(f"{name}: no valid data")
            continue
        details.extend(rows)
        if key == "tdf":
            result["tdf_points"] = len(rows)
            continue
        if point is None:
            point = (rows[0]["mu_ev"], rows[0]["temperature_k"])
            result.update(mu_ev=point[0], temperature_k=point[1])
        matched = [r for r in rows if (r["mu_ev"], r["temperature_k"]) == point]
        if not matched:
            issues.append(f"{name}: no matching (mu,T)")
            continue
        channels = {r["channel"]: r["trace_mean"] for r in matched}
        if len(channels) != len(matched):
            issues.append(f"{name}: ambiguous (mu,T,spin)")
            continue
        if set(channels) == {"unspecified"}:
            result[key] = channels["unspecified"]
        else:
            for spin, value in channels.items():
                result[f"{key}_{spin}"] = value
            if key in (
                "electronic_thermal_conductivity_w_mk",
                "electrical_conductivity_s_m",
                "sigma_seebeck_a_mk",
            ) and set(channels) == {"alpha", "beta"}:
                result[key] = sum(channels.values())
        if key == "seebeck_coefficient_uvk":
            result["seebeck_source"] = name
    if issues:
        result["transport_warning"] = " | ".join(issues)
    if details:
        result["transport_details"] = details
    return result
