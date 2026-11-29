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
- **Destination-partitioned state with Drive backup**: Local SQLite state is partitioned per `destination_folder_id` (e.g. `~/.local/share/supernote-drive-ocr/<destination_folder_id>/state.db`), and the latest WAL-consistent snapshot is synced as `.state.db` in the root of `destination_folder_id` (`sync_state_to_dest: true`) for seamless multi-machine sync and fresh-host recovery. No-op runs skip re-uploading when `.state.db` already exists remotely.

## System Prerequisites

Install local OCR system tools before installing Python dependencies:

```bash
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-eng ghostscript qpdf

# macOS (Homebrew)
brew install tesseract ghostscript qpdf
```

### NixOS

On NixOS, provide `python3`, `tesseract`, `ghostscript`, and `qpdf` along with `stdenv.cc.cc.lib` and `zlib` so prebuilt native Python wheels (such as `numpy`, `Pillow`, `lxml`, and `pikepdf`) can load inside `.venv`.

> `pkgs.tesseract` bundles all Tesseract language packs by default. For a smaller closure, replace `tesseract` with `(tesseract.override { enableLanguages = [ "eng" ]; })`.

**Option 1: Project shell (`shell.nix`)**

Use the included [shell.nix](shell.nix) in the repository root:

```nix
{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  packages = with pkgs; [
    python3
    tesseract
    ghostscript
    qpdf
  ];
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
    pkgs.stdenv.cc.cc.lib
    pkgs.zlib
  ];
}
```

Enter the shell and install Python dependencies:

```bash
nix-shell
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Then, while inside `nix-shell`, follow [Configuration & Usage](#configuration--usage) to create `config.yaml` and run `note-pipeline` commands. Once configured, subsequent or scheduled runs without an interactive shell can use:

```bash
nix-shell --run ".venv/bin/note-pipeline sync --config config.yaml"
```

**Option 2: Declarative system configuration (`/etc/nixos/configuration.nix`)**

Add the prerequisites and enable `nix-ld` so `.venv` wheels work directly in any shell:

```nix
environment.systemPackages = with pkgs; [
  python3
  tesseract
  ghostscript
  qpdf
];

programs.nix-ld.enable = true;
programs.nix-ld.libraries = with pkgs; [
  stdenv.cc.cc.lib
  zlib
];
```

Apply the configuration with `sudo nixos-rebuild switch`, then follow the standard [Installation](#installation) and [Configuration & Usage](#configuration--usage) steps below.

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
