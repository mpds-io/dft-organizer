import hashlib
import re
from pathlib import Path
import py7zr


def archive_folder_name(name: str) -> str:
    """Make one portable path component without merging similar calculation labels."""
    clean = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name).rstrip(".")
    if clean and clean == name:
        return name

    # Distinguish labels such as "Fe O", "Fe/O" and "Fe_O".
    suffix = hashlib.blake2s(name.encode(), digest_size=8).hexdigest()
    return f"{clean.strip('_')[:230] or 'calc'}_{suffix}"


def _member_folder(name: str) -> str:
    # ESDD uses these literal top-level labels to distinguish displacements
    # from the reference SCF. Keep the required space until both formats work.
    if re.fullmatch(r"forces calculation(?:_\d+)*", name, re.IGNORECASE):
        return name
    match = re.match(r"(fleur|abacus)\s+forces\b", name, re.IGNORECASE)
    if match:
        suffix = name[match.end():]
        return match[1] + " forces" + ("-" + archive_folder_name(suffix) if suffix else "")
    return archive_folder_name(name)


def compress_with_7z(source_dir: Path, archive_path: Path) -> bool:
    """Compress directory using py7zr without storing parent paths"""
    try:
        print(f"Archiving {source_dir} to {archive_path}...")

        with py7zr.SevenZipFile(archive_path, 'w', filters=[
            {"id": py7zr.FILTER_LZMA2, "preset": 9}
        ]) as archive:
            for path in source_dir.rglob("*"):
                if path.is_file():
                    relative = path.relative_to(source_dir)
                    folders = [
                        _member_folder(part) if i == 0 else archive_folder_name(part)
                        for i, part in enumerate(relative.parts[:-1])
                    ]
                    archive.write(
                        path,
                        arcname=Path(*folders, relative.name),
                    )

        return True
    except Exception as e:
        print(f"Error archiving {source_dir}: {e}")
        return False


def extract_7z(archive_path: Path, target_dir: Path) -> bool:
    """Unpack 7z archive to target dir"""
    try:
        print(f"Extracting {archive_path}...")

        with py7zr.SevenZipFile(archive_path, 'r') as archive:
            archive.extractall(path=target_dir)

        return True
    except Exception as e:
        print(f"Error extracting {archive_path}: {e}")
        return False
