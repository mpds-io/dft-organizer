"""Preserve CRYSTAL band, DOS and elastic data in their native file units."""

import re
import math

ELECTRON_FILES = {"BAND.DAT", "DOSS.DAT", "fort.25"}
NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[EDed][+-]?\d+)?")


def numbers(line):
    if NUMBER.sub("", line).strip():
        return []
    values = [float(v.upper().replace("D", "E")) for v in NUMBER.findall(line)]
    return values if all(map(math.isfinite, values)) else []


def fort25(text):
    blocks = []
    for block in text.split("-%-")[1:]:
        lines = block.splitlines()
        if not lines or lines[0][1:5] not in ("BAND", "DOSS"):
            continue
        kind = lines[0][1:5]
        header = numbers(lines[0][5:])
        if len(header) != 5 or len(lines) < 4:
            raise ValueError(f"Incomplete {kind} header")
        width, count = map(int, header[:2])
        bounds = numbers(lines[1])
        indices = numbers(lines[2])
        values = [x for line in lines[3:] for x in numbers(line)]
        if (
            len(bounds) != 2
            or len(indices) != 6
            or width <= 0
            or count <= 0
            or len(values) != width * count
        ):
            raise ValueError(f"Invalid {kind} block dimensions")
        blocks.append(
            dict(
                kind=kind,
                flag=lines[0][0],
                header=header,
                bounds=bounds,
                indices=indices,
                values=[values[i : i + width] for i in range(0, len(values), width)],
            )
        )
    return blocks


def side_properties(folder):
    result = {}
    issues = []
    for name in sorted(ELECTRON_FILES | {"ELASTIC.DAT"}):
        path = folder / name
        if not path.is_file():
            continue
        try:
            text = path.read_text()
            if name == "fort.25" or text.lstrip().startswith("-%-"):
                data = fort25(text)
            else:
                data = [
                    row for line in text.splitlines() if len(row := numbers(line)) >= 2
                ]
            if not data:
                raise ValueError("no numeric data")
            result[name] = data
        except (OSError, ValueError) as exc:
            issues.append(f"{name}: {exc}")
    row = {}
    if result:
        row["crystal_spectra"] = result
        for name, data in result.items():
            if isinstance(data[0], dict):
                for kind in ("BAND", "DOSS"):
                    blocks = [b for b in data if b["kind"] == kind]
                    if blocks:
                        row[f"{kind.lower()}_blocks"] = len(blocks)
            else:
                row[name.split(".")[0].lower() + "_rows"] = len(data)
    if issues:
        row["properties_warning"] = " | ".join(issues)
    return row
