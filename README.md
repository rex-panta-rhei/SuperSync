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

Install local OCR and PDF image-optimization tools before installing Python dependencies:

```bash
# Ubuntu / Debian (jbig2enc is optional if packaged/built on your release)
sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-eng ghostscript qpdf pngquant

# macOS (Homebrew)
brew install tesseract ghostscript qpdf jbig2enc pngquant
```

### NixOS

On NixOS, provide `python3`, `tesseract`, `ghostscript`, `qpdf`, `jbig2enc`, and `pngquant` along with `stdenv.cc.cc.lib` and `zlib` so prebuilt native Python wheels (such as `numpy`, `Pillow`, `lxml`, and `pikepdf`) can load inside `.venv`.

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
    jbig2enc
    pngquant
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
  jbig2enc
  pngquant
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

## OCR Optimization & Quality Tuning

Pages with completed Supernote **Real-Time Recognition (RTR)** text use Supernote's embedded MyScript recognition directly (`use_embedded_recognition: true`), skipping Tesseract completely for better handwriting accuracy and minimal PDF size.

The options below tune **Tesseract fallback pages** (Standard `.note` files or RTR pages whose recognition has not finished yet). Changing any rendering or OCR setting alters the cached pipeline signature and automatically re-processes existing notes on the next `sync`.

### Option Reference

| Option | Default | What it does | When to adjust |
| --- | --- | --- | --- |
| `ocr_force` | `false` | When `false`, OCRmyPDF runs with `skip_text=True` and grafts an invisible text layer onto the original vector PDF without rasterizing strokes. When `true`, OCRmyPDF strips existing text and rasterizes every page at 400 DPI (larger files, softer zoom). | Keep `false` for crisp, compact vector PDFs. Set `true` only if you write on PDF templates that already contain selectable digital text and want OCRmyPDF to rasterize and OCR the handwriting on top of them. |
| `ocr_optimize` | `1` | Controls PDF image optimization (`0`=none, `1`=lossless JBIG2/zlib, `2`=lossy `pngquant`/JBIG2, `3`=aggressive). | Use `2` alongside `jbig2enc` and `pngquant` if you use `vectorize: false`, `ocr_force: true`, or bitmap templates and want smaller output PDFs. |
| `ocr_strip_background` | `false` | Renders a temporary strokes-only PNG with Supernote's `BGLAYER` (ruled lines, grids, dots) hidden onto white, runs Tesseract on the clean strokes, and overlays the invisible text layer back onto the normal PDF (keeping your visible lines/grid intact). | Enable (`true`) for Standard `.note` files written on **lined, grid, or dotted templates**—especially if you see `[tesseract] lots of diacritics - possibly poor OCR`. Leave `false` if you write on blank pages or on printed form templates whose template text should also be OCR'd. |
| `ocr_pagesegmode` | `null` (PSM `3`) | Sets Tesseract's Page Segmentation Mode (`0`–`13`), controlling how Tesseract detects blocks and lines before recognizing characters. | Leave unset (`null` → PSM `3`, automatic layout) by default. Set `6` (*single uniform block*) for regular top-to-bottom handwritten notes, or `11` (*sparse text*) for diagrams, mind maps, and scattered margin annotations. |
| `ocr_oversample` | `null` | Minimum DPI (`72`–`1200`) passed to OCRmyPDF (`--oversample`) or Tesseract (`--dpi` in strokes-only mode). | Set to `300` (or `400`) if you write with a very fine pen (e.g. 0.2–0.3 mm needlepoint) or use `vectorize: false` and thin strokes break up during OCR. |
| `ocr_deskew` | `false` | Straightens tilted pages before OCR (note: triggers page rasterization in OCRmyPDF). | Enable only if handwritten pages are consistently slanted and you don't mind rasterized output. |

### Example Profiles (`config.yaml`)

**Lined, grid, or dotted Standard `.note` notebooks** (reduces ruled-line diacritic noise while keeping lines visible in the final PDF):

```yaml
vectorize: true
use_embedded_recognition: true
ocr_force: false
ocr_strip_background: true
ocr_pagesegmode: 6
```

**Diagrams, mind maps, or scattered margin notes:**

```yaml
ocr_force: false
ocr_strip_background: true
ocr_pagesegmode: 11
```

**Raster rendering (`vectorize: false`) or maximum compression for bitmap templates:**

```yaml
vectorize: false
ocr_force: false
ocr_optimize: 2
ocr_oversample: 300
```

**Handwriting written on top of text-bearing PDF forms/planners:**

```yaml
ocr_force: true
ocr_optimize: 2
```

## Running Tests

```bash
pytest
ruff check src tests
```
