import re
import struct
import sys
import wave
from datetime import datetime
from pathlib import Path

from mutagen.id3._file import ID3
from mutagen.id3._frames import COMM, TALB, TCON, TIT2
from mutagen.mp3 import MP3

ORIGINATOR = "WaveTag"
CODING_TAG = "WaveTag_Pipeline"
TODAY_STR = datetime.now().strftime("%Y-%m-%d")


def embed_wav_metadata(
    wav_path: Path, title: str, category: str, description: str
) -> None:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        bits = wf.getsampwidth() * 8
        ch = wf.getnchannels()
        ch_label = "mono" if ch == 1 else ("stereo" if ch == 2 else f"{ch}ch")

    data = wav_path.read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"Invalid RIFF WAVE header: {wav_path}")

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
            kept_chunks.append(
                chunk_id + struct.pack("<I", chunk_size) + chunk_body + pad
            )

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
    coding_hist = (
        f"A=PCM,F={sr},W={bits},M={ch_label},T={CODING_TAG}\r\n\x00".encode(
            "ascii"
        )
    )

    bext_body = (
        desc_bytes
        + orig_bytes
        + orig_ref
        + orig_date
        + orig_time
        + time_ref
        + version
        + umid
        + loudness
        + reserved
        + coding_hist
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


def embed_mp3_metadata(
    mp3_path: Path, title: str, category: str, description: str
) -> None:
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


def build_payload(audio_path: Path) -> tuple[str, str]:
    title = audio_path.stem
    base_stem = re.sub(r"\s+\d{2}$", "", title)
    parts = [p.strip() for p in base_stem.split(",") if p.strip()]
    category = parts[0] if parts else "Ambience"

    details = parts[1:] if len(parts) > 1 else []
    desc_id = (
        f"{category} recording ({', '.join(details)})"
        if details
        else f"{category} recording"
    )

    fmt = audio_path.suffix.lstrip(".").lower()
    if fmt == "wav":
        with wave.open(str(audio_path), "rb") as wf:
            ch = (
                "mono"
                if wf.getnchannels() == 1
                else ("stereo" if wf.getnchannels() == 2 else f"{wf.getnchannels()}ch")
            )
            sr_tag = f"{round(wf.getframerate() / 1000)}khz"
    else:
        mp3_info = MP3(str(audio_path)).info
        ch = "mono" if getattr(mp3_info, "channels", 2) == 1 else "stereo"
        sr_tag = f"{round(getattr(mp3_info, 'sample_rate', 44100) / 1000)}khz"

    raw_tags = [p.lower() for p in parts] + [fmt, ch, sr_tag]
    seen = set()
    clean_tags = [t for t in raw_tags if t and not (t in seen or seen.add(t))]
    return category, f"{desc_id} | Tags: {', '.join(clean_tags)}"


def main() -> None:
    target_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
    if not target_dir.is_dir():
        print(f"Error: directory not found: {target_dir}")
        sys.exit(1)

    count = 0
    for f in sorted(target_dir.rglob("*")):
        rel_parts = f.relative_to(target_dir).parts
        if not f.is_file() or any(p.startswith(".") for p in rel_parts):
            continue
        ext = f.suffix.lower()
        if ext not in {".wav", ".mp3"}:
            continue

        category, payload = build_payload(f)
        if ext == ".wav":
            embed_wav_metadata(f, f.stem, category, payload)
        else:
            embed_mp3_metadata(f, f.stem, category, payload)
        count += 1
        print(f"[SYNCED] {f.name}")

    print(f"\nDone! Synced internal metadata for {count} files.")


if __name__ == "__main__":
    main()
