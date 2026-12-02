from __future__ import annotations

import hashlib
import re
import shutil
import sys
from pathlib import Path

DRIVE_PREFIX_RE = re.compile(r"^drive-download-\d{8}T\d{6}Z-\d+-\d+$", re.IGNORECASE)


def sanitize_segment(name: str) -> str:
    """Fix macOS/SMB Private-Use-Area chars (U+F022 '/', U+F028 space, U+F029 dot) and Windows-illegal chars."""
    s = name.replace("\uf022", " - ")
    s = s.replace("\uf028", "").replace("\uf029", "")
    s = re.sub(r"[\uf000-\uf8ff]", "", s)
    s = re.sub(r'[<>:"/\\|?*]', "_", s)
    s = re.sub(r"\s+", " ", s).strip(" .")
    return s or "Unnamed"


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


GENERATED_FILES = {
    "sound_library_register.csv",
    "soundly_register_id.csv",
    "sound_library_final.csv",
    "sheet_export.csv",
    "review_report.md",
}


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 merge_drive_batch.py <target_dir> [--dry-run]")
        sys.exit(1)

    target_dir = Path(sys.argv[1]).resolve()
    dry_run = "--dry-run" in sys.argv[2:]
    raw_dir = target_dir / "raw_sources"

    if not target_dir.is_dir():
        print(f"Error: directory not found: {target_dir}")
        sys.exit(1)

    if not dry_run:
        raw_dir.mkdir(exist_ok=True)

    moved = 0
    skipped_dupes = 0
    renamed_collisions = 0
    skipped_junk = 0

    def move_into_raw(src_file: Path, rel_path: Path) -> None:
        nonlocal moved, skipped_dupes, renamed_collisions
        clean_parts = [sanitize_segment(p) for p in rel_path.parts[:-1]]
        clean_name = sanitize_segment(src_file.stem) + src_file.suffix.lower()
        dest = raw_dir.joinpath(*clean_parts, clean_name)

        if dest.exists():
            if md5_file(src_file) == md5_file(dest):
                skipped_dupes += 1
                if not dry_run:
                    src_file.unlink()
                return
            counter = 2
            while True:
                alt = dest.with_name(f"{dest.stem}_dup{counter:02d}{dest.suffix}")
                if not alt.exists():
                    dest = alt
                    break
                counter += 1
            renamed_collisions += 1

        if not dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src_file), str(dest))
        moved += 1

    for entry in sorted(target_dir.iterdir()):
        if entry.name.startswith("."):
            skipped_junk += 1
            continue
        if entry.name in {"raw_sources", "STAGED_SOUNDLY_ID", "STAGED_OUTPUT"}:
            continue

        if entry.is_file():
            if entry.name in GENERATED_FILES:
                continue
            move_into_raw(entry, Path(entry.name))
            continue

        if not entry.is_dir():
            continue

        is_drive_chunk = bool(DRIVE_PREFIX_RE.match(entry.name))

        for src_file in sorted(entry.rglob("*")):
            if not src_file.is_file():
                continue
            if src_file.name.startswith("."):
                skipped_junk += 1
                continue

            rel_path = src_file.relative_to(entry) if is_drive_chunk else src_file.relative_to(target_dir)
            move_into_raw(src_file, rel_path)

        if not dry_run:
            for hidden in entry.rglob(".*"):
                if hidden.is_file():
                    hidden.unlink()
            for sub in sorted(entry.rglob("*"), reverse=True):
                if sub.is_dir():
                    try:
                        sub.rmdir()
                    except OSError:
                        pass
            try:
                entry.rmdir()
            except OSError:
                pass

    mode = "[DRY RUN] " if dry_run else ""
    print(f"{mode}Consolidated into {raw_dir}:")
    print(f"  Moved files:        {moved}")
    print(f"  Identical dupes:    {skipped_dupes} (deduplicated across split zips)")
    print(f"  Name collisions:    {renamed_collisions} (kept both with _dupXX suffix)")
    print(f"  Hidden junk files:  {skipped_junk} skipped")


if __name__ == "__main__":
    main()