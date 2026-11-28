# Supernote Google Drive Offline OCR Pipeline (`supernote-drive-ocr`)

A Python pipeline that recursively syncs **Supernote `.note`** files from a Google Drive folder, renders each file locally to an ephemeral temporary PDF (`supernotelib`), uses **Supernote's embedded Real-Time Recognition (RTR) text** when available (falling back per page to **purely local/offline OCR** via `OCRmyPDF` + Tesseract) to extract plain text (`.txt`) and build a searchable final `.pdf`, and uploads both outputs to a **mirrored Google Drive destination folder** while strictly preserving destination-only and previously synced files.

## Key Behaviors

- **Recursive mirrored sync**: Preserves nested Google Drive folder structures from `source_folder_id` into `destination_folder_id`.
- **Hybrid `.note` RTR + 100% local/offline OCR fallback**: Uses `supernotelib` for `.note` → temporary PDF rendering and extracts embedded Supernote Real-Time Recognition text per page (`use_embedded_recognition: true`), overlaying an invisible vector-preserving PDF text layer (`textRenderMode=3`) without rasterization. Pages without embedded recognition text (Standard `.note` files or unrecognized pages) automatically fall back to local `ocrmypdf` + `tesseract-ocr`. No third-party OCR APIs are called.
- **Ephemeral local intermediates**: Downloaded `.note` files, temporary PDFs, and staged outputs live in per-document temporary directories and are removed automatically after upload or failure.
- **Destination-only file preservation**: Any files or folders manually placed in the destination Google Drive folder are never deleted or overwritten.
- **Non-destructive source deletions**: Deleting a `.note` file from source Google Drive leaves its destination `.pdf` and `.txt` intact.
- **Recreate on source modification**: Editing a `.note` file in source re-renders, re-OCRs, and refreshes its destination `.pdf` and `.txt`.
- **Date-postfix collision archiving**: If a `.note` file is deleted from source and later recreated at the same path, the preserved destination `.pdf` and `.txt` are renamed in place with a synchronized date postfix (e.g. `Meeting_2026-11-27.pdf` and `Meeting_2026-11-27.txt`, with `_2`, `_3`, ... tie-breakers for same-day repeats) so the newly synced file takes the canonical `Meeting.pdf` and `Meeting.txt` names.

## System Prerequisites

Install local OCR system tools before installing Python dependencies:

```bash
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-eng ghostscript qpdf

# macOS (Homebrew)
brew install tesseract ghostscript qpdf
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Configuration & Usage

1. Copy [config.example.yaml](config.example.yaml) to `config.yaml` and set `source_folder_id`, `destination_folder_id`, and `credentials_path`.
2. Authenticate and verify folder access:
   ```bash
   note-pipeline auth --config config.yaml
   ```
3. Preview planned sync actions without making changes:
   ```bash
   note-pipeline sync --config config.yaml --dry-run
   ```
4. Run incremental sync:
   ```bash
   note-pipeline sync --config config.yaml
   ```
5. Inspect state or verify destination integrity:
   ```bash
   note-pipeline status --config config.yaml
   note-pipeline verify --config config.yaml
   ```

## Running Tests

```bash
pytest
ruff check src tests
```
