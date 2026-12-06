# Supernote Google Drive Offline OCR Pipeline (`supernote-drive-ocr`)

A Python pipeline that recursively syncs **Supernote `.note`** files from a Google Drive folder, renders each file locally to an ephemeral temporary PDF (`supernotelib`), uses **Supernote's embedded Real-Time Recognition (RTR) text** when available (falling back per page to a **100% local Vision LLM via Ollama** by default, or optionally `OCRmyPDF` + Tesseract) to extract plain text (`.txt`) and build a searchable final `.pdf`, and uploads both outputs to a **mirrored Google Drive destination folder** while strictly preserving destination-only and previously synced files.

## Key Behaviors

- **Recursive mirrored sync**: Preserves nested Google Drive folder structures from `source_folder_id` into `destination_folder_id`.
- **Hybrid `.note` RTR + 100% local Ollama Vision LLM fallback**: Uses `supernotelib` for `.note` → vector PDF rendering and extracts embedded Supernote Real-Time Recognition text per page (`use_embedded_recognition: true`), overlaying an invisible vector-preserving PDF text layer (`textRenderMode=3`) without rasterization. Pages without embedded recognition text (Standard `.note` files or unrecognized pages) automatically fall back to a local Ollama Vision LLM (`ocr_backend: "ollama"`, default `qwen2.5vl:7b`)—or optionally `ocr_backend: "tesseract"` (`ocrmypdf` + `tesseract-ocr`). No third-party cloud OCR APIs are called.
- **Per-file fault isolation**: If Ollama is unavailable or fails on a non-RTR file, its temporary intermediates are cleaned up, no partial outputs are uploaded, the file is recorded as `failed` for automatic retry on the next sync, and the pipeline continues to the next item in the queue.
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

On NixOS, provide `python3`, `ollama` (for the default Vision LLM fallback), and optionally `tesseract`, `ghostscript`, `qpdf`, `jbig2enc`, and `pngquant` along with `stdenv.cc.cc.lib` and `zlib` so prebuilt native Python wheels (such as `numpy`, `Pillow`, `lxml`, and `pikepdf`) can load inside `.venv`.

> `pkgs.tesseract` bundles all Tesseract language packs by default. For a smaller closure, replace `tesseract` with `(tesseract.override { enableLanguages = [ "eng" ]; })`.
>
> For GPU-accelerated Ollama inside `shell.nix`, replace `ollama` with `ollama-vulkan` (cross-vendor), `ollama-rocm` (AMD), or `ollama-cuda` (NVIDIA; requires `import <nixpkgs> { config.allowUnfree = true; }` or `NIXPKGS_ALLOW_UNFREE=1`).

**Option 1: Self-contained project shell (`shell.nix`)**

Use the included [shell.nix](shell.nix) in the repository root (contains both Python/OCR prerequisites and `ollama` without modifying `/etc/nixos/configuration.nix`):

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
    ollama # CPU default; swap for ollama-vulkan, ollama-rocm, or ollama-cuda (unfree)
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

If you are using the default Ollama backend inside `nix-shell`, start the Ollama server for your session and pull the model once (models persist in `~/.ollama/models` across shell sessions):

```bash
ollama serve >/dev/null 2>&1 &
ollama pull qwen2.5vl:7b
```

Then, while inside `nix-shell`, follow [Configuration & Usage](#configuration--usage) to create `config.yaml` and run `note-pipeline` commands. Once configured, subsequent or scheduled runs without an interactive shell can use:

```bash
# If Ollama is already running (e.g. services.ollama or another host)
nix-shell --run ".venv/bin/note-pipeline sync --config config.yaml"

# Or fully self-contained (starts Ollama for the run and stops it on exit)
nix-shell --run 'ollama serve >/dev/null 2>&1 & OLLAMA_PID=$!; trap "kill $OLLAMA_PID 2>/dev/null || true" EXIT; sleep 2; .venv/bin/note-pipeline sync --config config.yaml'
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

services.ollama = {
  enable = true;
  # Optional GPU acceleration: "cuda" (NVIDIA) or "rocm" (AMD)
  # acceleration = "cuda";
};

programs.nix-ld.enable = true;
programs.nix-ld.libraries = with pkgs; [
  stdenv.cc.cc.lib
  zlib
];
```

Apply the configuration with `sudo nixos-rebuild switch`, pull your vision model (`ollama pull qwen2.5vl:7b`), and then follow the standard [Installation](#installation) and [Configuration & Usage](#configuration--usage) steps below.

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

## Local Vision LLM Setup (Ollama — Default Fallback)

By default, pages with completed Supernote **Real-Time Recognition (RTR)** text use Supernote's embedded MyScript recognition directly (`use_embedded_recognition: true`), and pages without embedded recognition text (Standard `.note` files or unrecognized pages) fall back to a local **Ollama Vision LLM** (`ocr_backend: "ollama"`).

### Install Ollama & Pull a Vision Model

- **NixOS (self-contained in `nix-shell`):** Included in [shell.nix](shell.nix) (see [Option 1 under NixOS](#nixos)). Start with `ollama serve >/dev/null 2>&1 &` inside `nix-shell` and run `ollama pull qwen2.5vl:7b` once (downloaded models persist in `~/.ollama/models`).
- **NixOS (system service in `/etc/nixos/configuration.nix`):** Enable `services.ollama.enable = true;` (see [Option 2 under NixOS](#nixos)), rebuild with `sudo nixos-rebuild switch`, and run `ollama pull qwen2.5vl:7b`.
- **macOS / Linux:** Install from [ollama.com](https://ollama.com), ensure `ollama serve` is running, and run:
  ```bash
  ollama pull qwen2.5vl:7b
  ```
- **Model tips:**
  - `qwen2.5vl:7b` (default): strong handwriting accuracy on GPU (8 GB+ VRAM) or patient CPU runs.
  - `qwen2.5vl:3b`: lighter and faster on CPU-only or 4–6 GB VRAM machines.
  - `gemma3:12b`: great alternative if you have 12 GB+ VRAM.
  - Running Ollama on another machine on your LAN? Set `ollama_base_url: "http://<host>:11434"` in `config.yaml`.

Verify connectivity and model availability with `note-pipeline auth --config config.yaml`.

> **Failure handling:** If Ollama is stopped, unreachable, or times out while processing a non-RTR `.note`, that file fails cleanly (all temp files are removed, no partial outputs are uploaded, the file is marked `failed` in `.state.db` to retry on the next sync), and the pipeline continues with the remaining files in the queue.

## OCR Optimization & Quality Tuning

Changing any rendering or OCR setting alters the cached pipeline signature and automatically re-processes existing notes on the next `sync`.

### Option Reference

| Option | Default | Applies to | What it does & when to adjust |
| --- | --- | --- | --- |
| `ocr_backend` | `"ollama"` | All fallback pages | Choose `"ollama"` (local Vision LLM, best handwriting accuracy, preserves vector PDFs) or `"tesseract"` (OCRmyPDF + Tesseract). |
| `ollama_base_url` | `"http://localhost:11434"` | `ollama` | Base URL of your local or LAN Ollama server. |
| `ollama_model` | `"qwen2.5vl:7b"` | `ollama` | Any vision-capable Ollama model tag. Changing the model automatically re-OCRs notes on the next sync. |
| `ollama_think` | `false` | `ollama` | Controls Ollama's `/api/generate` `think` flag. `false` disables reasoning traces on toggleable thinking models (and selects the lowest level on always-thinking models), automatically retrying without `think` on older Ollama servers that reject it. Set `true` to enable thinking on supported models. |
| `ollama_timeout_seconds` | `180.0` | `ollama` | Per-page HTTP timeout in seconds. Increase (e.g. `300`) on slower CPU-only hosts. |
| `ollama_prompt` | *(verbatim text prompt)* | `ollama` | Custom transcription instruction sent alongside each page image. |
| `ocr_strip_background` | `false` | `ollama` & `tesseract` | Hides Supernote's `BGLAYER` (ruled lines, grids, dots) onto solid white for the OCR pass while keeping the visible template in the final PDF. Helpful for lined/grid Standard `.note` files; leave `false` if you want printed form/template headings transcribed too. |
| `ocr_force` | `false` | `tesseract` | When `false`, OCRmyPDF runs with `skip_text=True` and grafts an invisible text layer onto the original vector PDF without rasterizing strokes. Set `true` only if you write on text-bearing PDF templates and want full raster OCR. |
| `ocr_optimize` | `1` | `tesseract` | PDF image optimization (`0`=none, `1`=lossless JBIG2/zlib, `2`=lossy `pngquant`/JBIG2, `3`=aggressive). |
| `ocr_pagesegmode` | `null` (PSM `3`) | `tesseract` | Tesseract Page Segmentation Mode (`0`–`13`): `6` (*uniform block*) for linear notes, `11` (*sparse text*) for diagrams/scattered annotations. |
| `ocr_oversample` | `null` | `tesseract` | Minimum DPI (`72`–`1200`) for OCRmyPDF `--oversample` / Tesseract `--dpi` (e.g. `300` for fine pens or `vectorize: false`). |
| `ocr_deskew` | `false` | `tesseract` | Straightens tilted pages before OCR (triggers page rasterization in OCRmyPDF). |

### Example Profiles (`config.yaml`)

**Default (Supernote RTR + local Ollama Vision LLM fallback, vector PDFs preserved):**

```yaml
vectorize: true
use_embedded_recognition: true
ocr_backend: "ollama"
ollama_base_url: "http://localhost:11434"
ollama_model: "qwen2.5vl:7b"
```

**CPU-only host with lined/grid Standard `.note` notebooks:**

```yaml
ocr_backend: "ollama"
ollama_model: "qwen2.5vl:3b"
ollama_timeout_seconds: 300
ocr_strip_background: true
```

**Legacy Tesseract backend (no Ollama service):**

```yaml
ocr_backend: "tesseract"
ocr_force: false
ocr_strip_background: true
ocr_pagesegmode: 6
```

## Running Tests

```bash
pytest
ruff check src tests
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Copyright 2026 `rex-panta-rhei` — see [NOTICE](NOTICE).
