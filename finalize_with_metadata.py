from __future__ import annotations

import csv
import re
import struct
import sys
import wave
from collections import Counter
from datetime import datetime
from pathlib import Path

from mutagen.id3._file import ID3
from mutagen.id3._frames import COMM, TALB, TCON, TIT2
from mutagen.mp3 import MP3

ORIGINATOR = "WaveTag"
CODING_TAG = "WaveTag_Pipeline"
TODAY_STR = datetime.now().strftime("%Y-%m-%d")


def embed_wav_metadata(wav_path: Path, title: str, category: str, description: str) -> str:
    """Embed BWF 'bext' Description and RIFF 'LIST-INFO' (INAM, IGNR, ICMT, ISFT) without altering PCM audio."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        bits = wf.getsampwidth() * 8
        ch = wf.getnchannels()
        ch_label = "mono" if ch == 1 else ("stereo" if ch == 2 else f"{ch}ch")

    data = wav_path.read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Non-standard or RF64 WAVE header")

    pos = 12
    kept_chunks = []
    while pos + 8 <= len(data):
        chunk_id = data[pos : pos + 4]
        chunk_size = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        padded_size = chunk_size + (chunk_size % 2)
        chunk_body = data[pos + 8 : pos + 8 + chunk_size]

        skip = chunk_id in (b"bext", b"id3 ", b"ID3 ") or (
            chunk_id == b"LIST" and chunk_body[:4] == b"INFO"
        )
        if not skip:
            pad = b"\x00" if (chunk_size % 2 == 1) else b""
            kept_chunks.append(chunk_id + struct.pack("<I", chunk_size) + chunk_body + pad)

        pos += 8 + padded_size

    desc_bytes = description.encode("ascii", "ignore")[:256].ljust(256, b"\x00")
    orig_bytes = ORIGINATOR.encode("ascii").ljust(32, b"\x00")
    orig_ref = b"".ljust(32, b"\x00")
    orig_date = TODAY_STR.encode("ascii").ljust(10, b"\x00")
    orig_time = b"00:00:00".ljust(8, b"\x00")
    time_ref = struct.pack("<Q", 0)
    version = struct.pack("<H", 1)
    umid = b"\x00" * 64
    loudness = b"\x00" * 10
    reserved = b"\x00" * 180
    coding_hist = f"A=PCM,F={sr},W={bits},M={ch_label},T={CODING_TAG}\r\n\x00".encode("ascii")

    bext_body = (
        desc_bytes + orig_bytes + orig_ref + orig_date + orig_time
        + time_ref + version + umid + loudness + reserved + coding_hist
    )
    bext_pad = b"\x00" if (len(bext_body) % 2 == 1) else b""
    bext_chunk = b"bext" + struct.pack("<I", len(bext_body)) + bext_body + bext_pad

    def info_subchunk(tag: bytes, text: str) -> bytes:
        raw = text.encode("utf-8", "ignore") + b"\x00"
        pad = b"\x00" if (len(raw) % 2 == 1) else b""
        return tag + struct.pack("<I", len(raw)) + raw + pad

    info_body = (
        b"INFO"
        + info_subchunk(b"INAM", title)
        + info_subchunk(b"IGNR", category)
        + info_subchunk(b"ICMT", description)
        + info_subchunk(b"ISFT", ORIGINATOR)
    )
    info_pad = b"\x00" if (len(info_body) % 2 == 1) else b""
    info_chunk = b"LIST" + struct.pack("<I", len(info_body)) + info_body + info_pad

    new_body = b"WAVE" + b"".join(kept_chunks) + bext_chunk + info_chunk
    wav_path.write_bytes(b"RIFF" + struct.pack("<I", len(new_body)) + new_body)
    return "BWF (bext) + RIFF INFO"


def embed_mp3_metadata(mp3_path: Path, title: str, category: str, description: str) -> str:
    """Embed clean ID3v2.3 metadata into staged MP3 copies."""
    audio = MP3(str(mp3_path))
    if audio.tags is None:
        audio.add_tags()
    assert isinstance(audio.tags, ID3)
    audio.tags.delall("TIT2")
    audio.tags.delall("TCON")
    audio.tags.delall("TALB")
    audio.tags.delall("COMM")
    audio.tags.add(TIT2(encoding=3, text=title))
    audio.tags.add(TCON(encoding=3, text=category))
    audio.tags.add(TALB(encoding=3, text=f"Sound Library - {category}"))
    audio.tags.add(COMM(encoding=3, lang="eng", desc="Description", text=description))
    audio.save(v2_version=3)
    return "ID3v2.3 (TIT2, TCON, COMM)"


def build_description_and_tags(
    soundly_filename: str, category: str, fmt: str, channels: str, sr_hz: str
) -> tuple[str, str]:
    stem = Path(soundly_filename).stem
    base_stem = re.sub(r"\s+\d{2}$", "", stem)
    parts = [p.strip() for p in base_stem.split(",") if p.strip()]

    details = [p for p in parts if p.lower() != category.lower()]
    description = f"{category} recording ({', '.join(details)})" if details else f"{category} recording"

    sr_tag = f"{round(int(sr_hz) / 1000)}khz" if sr_hz.isdigit() and int(sr_hz) > 0 else ""
    raw_tags = [p.lower() for p in parts] + [fmt.lower(), channels.lower(), sr_tag]
    seen = set()
    clean_tags = [t for t in raw_tags if t and not (t in seen or seen.add(t))]
    return description, ", ".join(clean_tags)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 finalize_with_metadata.py <target_dir>")
        sys.exit(1)

    target_dir = Path(sys.argv[1]).resolve()
    if not target_dir.is_dir():
        print(f"Error: directory not found: {target_dir}")
        sys.exit(1)

    staged_dir = target_dir / "STAGED_SOUNDLY_ID"
    tech_csv = target_dir / "sound_library_register.csv"
    soundly_csv = target_dir / "soundly_register_id.csv"
    final_csv = target_dir / "sound_library_final.csv"
    final_md = target_dir / "review_report.md"

    with tech_csv.open("r", encoding="utf-8") as f:
        tech_rows = {r["Asset_ID"]: r for r in csv.DictReader(f)}

    with soundly_csv.open("r", encoding="utf-8") as f:
        soundly_rows = list(csv.DictReader(f))

    merged_rows = []
    embedded_ok = 0
    embed_errors = 0

    for s in soundly_rows:
        aid = s["Asset_ID"]
        t = tech_rows[aid]
        orig_folder = Path(t["Original_Folder"])
        proposed_name = s["Proposed_Filename_ID"]
        category = s.get("Category") or t.get("Category") or "Ambience"
        staged_file = (staged_dir / proposed_name) if str(orig_folder) == "." else (staged_dir / orig_folder / proposed_name)

        if not staged_file.exists():
            raise FileNotFoundError(f"Expected staged file not found: {staged_file}")

        title = Path(proposed_name).stem
        desc_id, search_tags_id = build_description_and_tags(
            proposed_name, category, t["Format"], t["Channels"], t["Sample_Rate_Hz"]
        )
        embed_payload = f"{desc_id} | Tags: {search_tags_id}"

        embed_fail_note = ""
        try:
            if staged_file.suffix.lower() == ".wav":
                embed_status = embed_wav_metadata(staged_file, title, category, embed_payload)
            elif staged_file.suffix.lower() == ".mp3":
                embed_status = embed_mp3_metadata(staged_file, title, category, embed_payload)
            else:
                embed_status = "Skipped"
            embedded_ok += 1
        except Exception as exc:
            embed_status = f"Failed ({exc})"
            embed_fail_note = f"Metadata injection failed: {exc}"
            embed_errors += 1

        reasons = [] if t["Flag_Reason"] == "None" else [t["Flag_Reason"]]
        if embed_fail_note:
            reasons.append(embed_fail_note)

        en_hits = re.findall(r"\[EN\] [^,]+", s["All_Detected_527"])
        if en_hits:
            reasons.append(f"Additional audio detections: {', '.join(en_hits[:4])}")

        is_flagged = bool(reasons) or s["Review_Status"] == "NEEDS_REVIEW"

        merged_rows.append({
            "Asset_ID": aid,
            "Library": t.get("Library") or t.get("Batch") or target_dir.name,
            "Original_Folder": t["Original_Folder"],
            "Original_Filename": t["Original_Filename"],
            "Proposed_Filename_Soundly_ID": proposed_name,
            "Notes": s.get("Notes", "-"),
            "Category": category,
            "Description_ID": desc_id,
            "Search_Tags_ID": search_tags_id,
            "Embedded_Metadata": embed_status,
            "All_Detected_527": s["All_Detected_527"],
            "Format": t["Format"],
            "Channels": t["Channels"],
            "Sample_Rate_Hz": t["Sample_Rate_Hz"],
            "Duration_Sec": t["Duration_Sec"],
            "File_Size_MB": t["File_Size_MB"],
            "MD5_Hash": t["MD5_Hash"],
            "Review_Status": "NEEDS_REVIEW" if is_flagged else "READY",
            "Flag_Reason": "; ".join(reasons) if reasons else "None",
        })

    if not merged_rows:
        print("No assets found to finalize.")
        return

    with final_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=merged_rows[0].keys())
        writer.writeheader()
        writer.writerows(merged_rows)

    total_files = len(merged_rows)
    total_sec = sum(int(r["Duration_Sec"]) for r in merged_rows)
    total_mb = sum(float(r["File_Size_MB"]) for r in merged_rows)
    cat_counts = Counter(r["Category"] for r in merged_rows)
    fmt_counts = Counter(r["Format"] for r in merged_rows)
    sr_counts = Counter(r["Sample_Rate_Hz"] for r in merged_rows)
    flagged = [r for r in merged_rows if r["Review_Status"] == "NEEDS_REVIEW"]
    ready = total_files - len(flagged)
    external_dupes = sum(1 for r in merged_rows if "EXTERNAL DUPLICATE" in r["Flag_Reason"] or "CROSS-BATCH DUPLICATE" in r["Flag_Reason"])
    internal_dupes = sum(1 for r in merged_rows if "DUPLICATE (MD5)" in r["Flag_Reason"] and "EXTERNAL DUPLICATE" not in r["Flag_Reason"] and "CROSS-BATCH DUPLICATE" not in r["Flag_Reason"])

    cat_summary = ", ".join(f"{k}: {v}" for k, v in cat_counts.most_common())
    fmt_summary = ", ".join(f"{k}: {v}" for k, v in fmt_counts.most_common())
    sr_summary = ", ".join(f"{k} Hz: {v}" for k, v in sr_counts.most_common(5))
    source_label = "raw_sources/" if (target_dir / "raw_sources").is_dir() else f"{target_dir.name}/"

    lines = [
        f"# WaveTag Audio Library Review Report ({target_dir.name})",
        "",
        "## 1. Library Summary",
        f"- **Total Assets Audited:** {total_files} audio files (total duration {total_sec // 60}m {total_sec % 60}s / {total_mb:,.2f} MB).",
        f"- **Category Distribution:** {cat_summary}.",
        f"- **Format & Sample Rate Distribution:** {fmt_summary} | Top sample rates: {sr_summary}.",
        f"- **Internal Metadata Injection:** {embedded_ok}/{total_files} staged files updated (BWF `bext` + RIFF `INFO` for `.wav`, ID3v2.3 for `.mp3`; failed: {embed_errors}).",
        f"- **Ready Status (READY):** {ready} files.",
        f"- **Manual Review Required (NEEDS_REVIEW):** {len(flagged)} files.",
        f"- **MD5 Duplicate Detection:** {internal_dupes} internal duplicates, {external_dupes} external duplicates (matching sibling libraries).",
        f"- **Source File Protection:** All source files in `{source_label}` remain untouched; renamed and metadata-embedded copies are stored in `STAGED_SOUNDLY_ID/`.",
        "",
        "## 2. Manual Review Notes",
        f"- **External & Internal Duplicates:** Found {external_dupes} files matching sibling libraries (MD5) and {internal_dupes} internal duplicates. Confirm removal of duplicate copies in the final library.",
        f"- **Mixed Formats (.mp3 vs .wav):** Found {fmt_counts.get('MP3', 0)} `.mp3` files in this library. Confirm whether to retain, convert, or separate lossy assets.",
        "- **Generic Folders & Unclear Filenames:** Assets in generic folders or named `ZOOM*` / `FOLDER*` are flagged `NEEDS_REVIEW` for manual confirmation without guessing.",
        "",
        "### Flagged Assets",
        "| Asset ID | Category | Original File | Proposed Filename (Soundly ID) | Flag / Review Reason |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for r in flagged:
        orig = f"{r['Original_Folder']}/{r['Original_Filename']}"
        lines.append(
            f"| {r['Asset_ID']} | {r['Category']} | `{orig}` | `{r['Proposed_Filename_Soundly_ID']}` | {r['Flag_Reason']} |"
        )

    final_md.write_text("\n".join(lines), encoding="utf-8")
    print(
        f"Done! Embedded metadata on {embedded_ok}/{total_files} files (errors: {embed_errors}).\n"
        f"Wrote {final_csv} and {final_md} ({ready} READY, {len(flagged)} NEEDS_REVIEW)."
    )


if __name__ == "__main__":
    main()