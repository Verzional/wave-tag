# WaveTag

Automated audio library intake, neural acoustic tagging in Bahasa Indonesia, deterministic PCM health auditing, and lossless BWF/RIFF/ID3 metadata embedding for **Soundly** and **Pro Tools** workflows.

---

## Pipeline Overview

```text
  Google Drive / Split Archives
               │
               ▼
  [1] merge_drive_batch.py        ──► Consolidates chunks, sanitizes Unicode/SMB paths, MD5-dedups
               │                      └─► raw_sources/ (untouched originals)
               ▼
  [2] audit_and_stage.py          ──► PCM WAV health audit + intra/cross-batch MD5 deduplication
               │                      └─► sound_library_register.csv
               ▼
  [3] soundly_audio_tagger_id.py  ──► Adaptive PANNs Cnn14 tagging (ID) + DSP notes + .jsonl cache
               │                      └─► STAGED_SOUNDLY_ID/ + soundly_register_id.csv + sheet_export.csv
               ▼
  [4] finalize_with_metadata.py   ──► Zero-re-encode BWF bext / RIFF INFO / ID3v2.3 injection
               │                      └─► sound_library_final.csv + review_report.md
               ▼
  [5] sync_metadata.py            ──► Re-syncs internal headers after manual Soundly/finder renames
```

---

## Key Features

- **Split-Archive Merge & Unicode Sanitization (`merge_drive_batch.py`)**
  Flattens `drive-download-*` split archive folders into `raw_sources/`, strips hidden junk files, normalizes macOS/SMB Private-Use-Area characters (`U+F022`, `U+F028`, `U+F029`) and Windows-illegal characters, deduplicates identical MD5 files across split zips, and suffixes colliding names with `_dupXX`. Supports `--dry-run`.
- **WAV Health & Cross-Batch MD5 Deduplication (`audit_and_stage.py`)**
  Inspects audio headers via `mutagen` and runs deterministic 16-bit PCM checks for empty frames, unreadable headers, near-silence, and digital clipping (`>= 0 dBFS`). Detects intra-batch duplicates and cross-batch duplicates against prior `*/sound_library_final.csv` registers, while flagging opaque recorder names (`ZOOM*`, `REC*`), generic folders, and lossy `.mp3` assets.
- **Adaptive PANNs Cnn14 Tagging & DSP Notes (`soundly_audio_tagger_id.py`)**
  Analyzes `.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`, and `.aac` recordings using adaptive sliding windows (short clips <= 15s, full 10s scan <= 3m, and 18 evenly spaced 10s slices for longer recordings). Maps AudioSet predictions into clean Bahasa Indonesia Soundly titles (`Category, [Location], [Scene], [Events...]`), applies context-aware false-positive gating, and logs DSP/recording notes (`mic movement at start`, `wind blow`, `mic feedback`, `music`).
- **Instant `--retag` Probability Cache**
  Persists raw per-file predictions and peak timestamps in `.tagger_raw_v2.jsonl`. Re-running with `--retag` rebuilds `STAGED_SOUNDLY_ID/`, `soundly_register_id.csv`, and `sheet_export.csv` in seconds without re-running neural inference (`--fresh` forces a clean scan).
- **Zero-Re-Encode BWF `bext` / RIFF `LIST-INFO` / ID3v2.3 Injection (`finalize_with_metadata.py`)**
  Embeds Broadcast Wave (`bext`) `Description`, `Originator` (`WaveTag`), `OriginationDate`, and `CodingHistory` alongside RIFF `LIST-INFO` (`INAM`, `IGNR`, `ICMT`, `ISFT`) into `.wav` files without touching PCM audio chunks, and writes ID3v2.3 (`TIT2`, `TCON`, `TALB`, `COMM`) tags into `.mp3` files. Generates `sound_library_final.csv` and `review_report.md`.
- **Cross-Platform Header Resync (`sync_metadata.py`)**
  Standalone utility that parses manually edited filenames inside any target directory (or the script's directory by default) and refreshes internal `.wav` BWF/RIFF and `.mp3` ID3v2.3 metadata to stay synchronized with Soundly and Pro Tools.

---

## Setup

### Prerequisites
- Python 3.10+
- `ffmpeg` (required by `librosa` / `audioread` for decoding `.mp3`, `.m4a`, `.ogg`, and `.aac` files)
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt install ffmpeg`

### Installation

```bash
git clone https://github.com/<your-username>/wave-tag.git && cd wave-tag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** On the first neural tagging run, `panns-inference` downloads the AudioSet `Cnn14` checkpoint into your local PANNs cache directory.

---

## CLI Usage

Assume your batch folder is `batch_01/` containing extracted folders or `drive-download-*` directories:

```bash
# 1. Preview archive consolidation without moving files
python3 merge_drive_batch.py batch_01 --dry-run

# 1b. Consolidate split archives into batch_01/raw_sources/
python3 merge_drive_batch.py batch_01

# 2. Audit technical specs, PCM WAV health, and cross-batch MD5 duplicates
python3 audit_and_stage.py batch_01

# 3. Run PANNs acoustic tagging & stage renamed copies into batch_01/STAGED_SOUNDLY_ID/
python3 soundly_audio_tagger_id.py batch_01

# 3b. Re-generate staged names & CSVs instantly from .tagger_raw_v2.jsonl (or use --fresh to rescan)
python3 soundly_audio_tagger_id.py batch_01 --retag

# 4. Inject lossless BWF/RIFF/ID3 metadata and generate final register + review report
python3 finalize_with_metadata.py batch_01

# 5. Optional: re-sync internal metadata after manual filename edits in any folder
python3 sync_metadata.py batch_01/STAGED_SOUNDLY_ID
```

---

## Output Artifacts

| Artifact | Produced By | Purpose |
| :--- | :--- | :--- |
| `raw_sources/` | `merge_drive_batch.py` | Consolidated, Unicode-sanitized source audio files (never modified after intake). |
| `STAGED_SOUNDLY_ID/` | `soundly_audio_tagger_id.py` | Renamed Soundly-ready copies with embedded BWF/RIFF/ID3 metadata after finalization. |
| `sheet_export.csv` | `soundly_audio_tagger_id.py` | Clean 3-column spreadsheet export (`File Name`, `Renamed Files`, `Notes`). |
| `sound_library_final.csv` | `finalize_with_metadata.py` | Master asset register merging technical specs, MD5 hashes, Indonesian tags, and review flags. |
| `review_report.md` | `finalize_with_metadata.py` | Batch summary and Markdown table of `NEEDS_REVIEW` assets for manual verification. |
