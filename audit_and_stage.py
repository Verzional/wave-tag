from __future__ import annotations

import csv
import hashlib
import math
import re
import struct
import sys
import wave
from pathlib import Path

from mutagen._file import File as MutagenFile  # type: ignore[import-private]

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}

CATEGORY_MAP = {
    "ATM": ("AMB", "Ambience"),
    "ATMOS": ("AMB", "Ambience"),
    "AMBIENCE": ("AMB", "Ambience"),
    "AMBIENT": ("AMB", "Ambience"),
    "BG": ("AMB", "Ambience"),
    "SFX": ("SFX", "SFX"),
    "FX": ("SFX", "SFX"),
    "EFFECT": ("SFX", "SFX"),
    "FOLEY": ("FOL", "Foley"),
    "FOLLEY": ("FOL", "Foley"),
    "FOL": ("FOL", "Foley"),
    "BINATANG": ("ANM", "Animals"),
    "ANIMAL": ("ANM", "Animals"),
    "ADZAN": ("VOX", "Voice"),
    "VO": ("VOX", "Voice"),
    "VOICE": ("VOX", "Voice"),
    "MUS": ("MUS", "Music"),
    "BGM": ("MUS", "Music"),
    "RADIO": ("BRC", "Broadcast"),
    "TV": ("BRC", "Broadcast"),
    "SIARAN": ("BRC", "Broadcast"),
    "KOMENTATOR": ("BRC", "Broadcast"),
}

OPAQUE_PATTERNS = [
    r"^ZOOM[\s_-]*\d+$",
    r"^REC[\s_-]*\d+$",
    r"^TRACK[\s_-]*\d+$",
    r"^AUDIO[\s_-]*\d+$",
    r"^MRT[\s_-]*\d+$",
    r"^FOLDER[\s_-]*\d+$",
    r"^\d{2,}$",
]

GENERIC_FOLDERS = {"AUDIO", "STOCK ZOOM NEW", "ZOOM", "FOLDER01", "FOLDER0_2"}


def tokenize(text: str) -> list[str]:
    cleaned = re.sub(r"[^\w\s-]", " ", text.upper())
    return [t for t in re.split(r"[\s_-]+", cleaned) if t]


def get_md5(filepath: Path) -> str:
    h = hashlib.md5()
    with filepath.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


EXCLUDED_DIRS = {"STAGED_SOUNDLY_ID", "STAGED_OUTPUT", "__pycache__"}


def resolve_source_root(target_dir: Path) -> Path:
    """Use raw_sources/ if present, otherwise scan target_dir directly."""
    raw_root = target_dir / "raw_sources"
    return raw_root if raw_root.is_dir() else target_dir


def is_ignored_path(path: Path, root: Path) -> bool:
    rel_parts = path.relative_to(root).parts
    return any(p.startswith(".") or p in EXCLUDED_DIRS for p in rel_parts)


def load_prior_library_md5s(current_dir: Path) -> dict[str, str]:
    """Load MD5 hashes from sibling sound_library_final.csv registers to catch external duplicates."""
    prior: dict[str, str] = {}
    parent_root = current_dir.parent
    if not parent_root.is_dir():
        return prior
    for reg in sorted(parent_root.glob("*/sound_library_final.csv")):
        if reg.parent.resolve() == current_dir.resolve():
            continue
        lib_label = reg.parent.name
        try:
            with reg.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    h = row.get("MD5_Hash", "").strip()
                    if h and h not in prior:
                        prior[h] = (
                            f"{lib_label}/{row.get('Original_Folder', '')}/{row.get('Original_Filename', '')}"
                        )
        except Exception:
            pass
    return prior


def analyze_wav_health(filepath: Path) -> list[str]:
    """Deterministic PCM WAV check for corrupt headers, silence, or digital clipping."""
    flags: list[str] = []
    if filepath.suffix.lower() != ".wav":
        return flags
    try:
        with wave.open(str(filepath), "rb") as wf:
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            if n_frames == 0:
                return ["Empty audio (0 frames)"]
            if sampwidth != 2:
                return flags

            frames_to_read = min(n_frames, wf.getframerate() * 30)
            raw = wf.readframes(frames_to_read)
            samples = struct.unpack(f"<{len(raw) // 2}h", raw)
            if not samples:
                return flags

            peak = max(abs(s) for s in samples)
            rms = math.sqrt(sum(s * s for s in samples) / len(samples))

            if peak >= 32766:
                flags.append("Possible digital clipping (peak >= 0 dBFS)")
            if rms < 32:
                flags.append("Very low signal / near silence in first 30s")
    except Exception as exc:
        flags.append(f"Unreadable/non-PCM WAV header ({exc})")
    return flags


def infer_category(rel_parts: tuple[str, ...], stem: str) -> tuple[str, str]:
    path_upper = " ".join(rel_parts + (stem,)).upper()
    if "GUN FOLLEY" in path_upper or "FOLEY" in path_upper:
        return "FOL", "Foley"
    if "GAME_SOUND" in path_upper or "GAME SOUND" in path_upper:
        return "SFX", "SFX"
    if any(
        k in path_upper for k in ("SIARAN TV", "SIARAN BOLA", "KOMENTATOR", "RADIO")
    ):
        return "BRC", "Broadcast"
    if "BINATANG" in path_upper:
        return "ANM", "Animals"
    if "ADZAN" in path_upper:
        return "VOX", "Voice"
    if any(
        k in path_upper
        for k in ("SFX", "STOK EFFECT", "HANDPHONE", "ELECTRONIC", "GUNSHOT")
    ):
        return "SFX", "SFX"

    for part in rel_parts:
        toks = tokenize(part)
        if toks and toks[0] in CATEGORY_MAP:
            return CATEGORY_MAP[toks[0]]
    return "AMB", "Ambience"


def inspect_audio(filepath: Path, source_root: Path, library_name: str) -> dict:
    rel_dir = filepath.parent.relative_to(source_root)
    rel_parts = rel_dir.parts
    cat_code, cat_label = infer_category(rel_parts, filepath.stem)

    try:
        audio = MutagenFile(filepath)
        info = getattr(audio, "info", None)
    except Exception:
        info = None

    channels = getattr(info, "channels", 0) if info else 0
    sample_rate = getattr(info, "sample_rate", 0) if info else 0
    length = getattr(info, "length", 0.0) if info else 0.0

    ch_str = (
        "Mono" if channels == 1 else ("Stereo" if channels == 2 else f"{channels}ch")
    )
    dur_sec = max(1, round(length)) if length else 0
    ext = filepath.suffix.lower()

    flags: list[str] = []
    stem_clean = filepath.stem.strip().upper()
    if any(re.match(pat, stem_clean) for pat in OPAQUE_PATTERNS):
        flags.append("Unclear source filename — manual content confirmation needed")
    if any(p.upper() in GENERIC_FOLDERS for p in rel_parts):
        flags.append("Generic/non-specific source folder — category verification needed")
    if ext == ".mp3":
        flags.append(
            "Lossy MP3 format in library — confirm format policy"
        )
    if dur_sec > 900:
        flags.append(
            f"Very long recording ({dur_sec // 60}m {dur_sec % 60}s) — verify if raw/unedited"
        )
    if not info:
        flags.append("Unreadable audio metadata header")

    flags.extend(analyze_wav_health(filepath))

    return {
        "library": library_name,
        "orig_rel_dir": "." if str(rel_dir) == "." else str(rel_dir),
        "orig_name": filepath.name,
        "cat_code": cat_code,
        "cat_label": cat_label,
        "format": ext.lstrip(".").upper(),
        "channels": ch_str,
        "sample_rate": sample_rate,
        "duration_sec": dur_sec,
        "size_mb": round(filepath.stat().st_size / (1024 * 1024), 2),
        "md5": get_md5(filepath),
        "flags": flags,
    }


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 audit_and_stage.py <target_dir>")
        sys.exit(1)

    target_dir = Path(sys.argv[1]).resolve()
    if not target_dir.is_dir():
        print(f"Error: directory not found: {target_dir}")
        sys.exit(1)

    source_root = resolve_source_root(target_dir)
    register_csv = target_dir / "sound_library_register.csv"
    prior_md5s = load_prior_library_md5s(target_dir)

    all_files = sorted(f for f in source_root.rglob("*") if f.is_file())
    junk_count = sum(1 for f in all_files if f.name.startswith("."))
    audio_files = [
        f
        for f in all_files
        if not is_ignored_path(f, source_root) and f.suffix.lower() in AUDIO_EXTS
    ]

    print(
        f"Auditing {len(audio_files)} audio files in {source_root} (audit-only, zero duplicate copies)..."
    )
    records = [inspect_audio(f, source_root, target_dir.name) for f in audio_files]

    md5_seen: dict[str, str] = {}
    internal_dupes = 0
    external_dupes = 0

    for idx, rec in enumerate(records, start=1):
        rec["asset_id"] = f"SND-{idx:04d}"
        h = rec["md5"]

        if h in prior_md5s:
            rec["flags"].append(f"EXTERNAL DUPLICATE (MD5) matching {prior_md5s[h]}")
            external_dupes += 1
        elif h in md5_seen:
            rec["flags"].append(f"DUPLICATE (MD5) matching {md5_seen[h]}")
            internal_dupes += 1
        else:
            md5_seen[h] = f"{rec['orig_rel_dir']}/{rec['orig_name']}"

        rec["status"] = "NEEDS_REVIEW" if rec["flags"] else "READY"

    fieldnames = [
        "Asset_ID",
        "Library",
        "Original_Folder",
        "Original_Filename",
        "Category_Code",
        "Category",
        "Format",
        "Channels",
        "Sample_Rate_Hz",
        "Duration_Sec",
        "File_Size_MB",
        "MD5_Hash",
        "Review_Status",
        "Flag_Reason",
    ]
    with register_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "Asset_ID": r["asset_id"],
                    "Library": r["library"],
                    "Original_Folder": r["orig_rel_dir"],
                    "Original_Filename": r["orig_name"],
                    "Category_Code": r["cat_code"],
                    "Category": r["cat_label"],
                    "Format": r["format"],
                    "Channels": r["channels"],
                    "Sample_Rate_Hz": r["sample_rate"],
                    "Duration_Sec": r["duration_sec"],
                    "File_Size_MB": r["size_mb"],
                    "MD5_Hash": r["md5"],
                    "Review_Status": r["status"],
                    "Flag_Reason": "; ".join(r["flags"]) if r["flags"] else "None",
                }
            )

    total_sec = sum(r["duration_sec"] for r in records)
    total_mb = sum(r["size_mb"] for r in records)
    flagged = sum(1 for r in records if r["status"] == "NEEDS_REVIEW")
    print(
        f"Done! Wrote {register_csv}\n"
        f"  Total: {len(records)} files ({total_sec // 60}m {total_sec % 60}s / {total_mb:.1f} MB) | "
        f"Skipped hidden: {junk_count}\n"
        f"  READY: {len(records) - flagged} | NEEDS_REVIEW: {flagged} | "
        f"Internal dupes: {internal_dupes} | External dupes: {external_dupes}"
    )


if __name__ == "__main__":
    main()
