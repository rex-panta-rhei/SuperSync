"""Local offline OCR engines: Supernote RTR overlay, Ollama Vision LLM, and Tesseract fallback."""

from __future__ import annotations

import base64
import csv
import io
import json
import logging
import re
import statistics
import subprocess
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Protocol

import ocrmypdf
from pypdf import PageObject, PdfReader, PdfWriter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from note_pipeline.config import DEFAULT_OLLAMA_OCR_PROMPT
from note_pipeline.models import OcrResult, PageRecognition, RecognizedWord

logger = logging.getLogger(__name__)

_FONT_LOCK = threading.Lock()
_OVERLAY_FONT_NAME: str | None = None
_OCR_SKIPPED_RE = re.compile(r"^\s*\[OCR skipped on page\(s\)\s+[0-9,\-\s]+\]\s*$")
_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\n(.*?)\n```\s*$", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)


class OcrEngine(Protocol):
    """Protocol for producing a searchable PDF and plain-text .txt from a rendered PDF."""

    def process(
        self,
        temp_pdf_path: Path,
        output_pdf_path: Path,
        output_txt_path: Path,
        *,
        embedded_pages: dict[int, PageRecognition] | None = None,
        strokes_only_images: dict[int, Path] | None = None,
        ocr_page_images: dict[int, Path] | None = None,
    ) -> OcrResult: ...


def _normalize_plain_text(raw_text: str) -> str:
    """Normalize OCR or embedded recognition text into clean UTF-8 lines."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    return "\n".join(lines).strip() + ("\n" if lines and any(lines) else "")


def _get_overlay_font() -> str:
    """Thread-safely register ReportLab's bundled Unicode TrueType font (Vera)."""
    global _OVERLAY_FONT_NAME
    if _OVERLAY_FONT_NAME is not None:
        return _OVERLAY_FONT_NAME
    with _FONT_LOCK:
        if _OVERLAY_FONT_NAME is not None:
            return _OVERLAY_FONT_NAME
        try:
            if "Vera" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("Vera", "Vera.ttf"))
            _OVERLAY_FONT_NAME = "Vera"
        except Exception:
            _OVERLAY_FONT_NAME = "Helvetica"
        return _OVERLAY_FONT_NAME


def _encode_for_font(text: str, font_name: str) -> str:
    if font_name == "Helvetica":
        return text.encode("latin-1", errors="replace").decode("latin-1")
    return text


def _group_words_into_lines(words: list[RecognizedWord]) -> list[list[RecognizedWord]]:
    """Group positioned words into visual reading lines (top-to-bottom, left-to-right)."""
    heights = [w.height for w in words if w.height is not None and w.height > 0]
    line_tol = max(2.0, (statistics.median(heights) * 0.5) if heights else 3.0)

    def _center_y(word: RecognizedWord) -> float:
        assert word.y is not None and word.height is not None
        return word.y + word.height * 0.5

    ordered = sorted(words, key=lambda w: (_center_y(w), w.x if w.x is not None else 0.0))
    lines: list[list[RecognizedWord]] = []
    line_centers: list[float] = []

    for word in ordered:
        cy = _center_y(word)
        if lines and abs(cy - line_centers[-1]) <= line_tol:
            lines[-1].append(word)
            line_centers[-1] = sum(_center_y(w) for w in lines[-1]) / len(lines[-1])
        else:
            lines.append([word])
            line_centers.append(cy)

    for line in lines:
        line.sort(key=lambda w: w.x if w.x is not None else 0.0)
    return lines


def _build_invisible_text_overlay(
    page_rec: PageRecognition,
    page_width: float,
    page_height: float,
    *,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
) -> PageObject:
    """Create a single-page PDF containing invisible (textRenderMode=3) embedded text."""
    font_name = _get_overlay_font()
    buf = io.BytesIO()
    cvs = canvas.Canvas(buf, pagesize=(page_width, page_height))
    if origin_x != 0.0 or origin_y != 0.0:
        cvs.translate(origin_x, origin_y)

    boxed_words = [
        w
        for w in page_rec.words
        if w.text.strip()
        and w.x is not None
        and w.y is not None
        and w.width is not None
        and w.height is not None
    ]

    if boxed_words:
        coord_w = (
            page_rec.coord_width
            if page_rec.coord_width and page_rec.coord_width > 0
            else 157.8
        )
        coord_h = (
            page_rec.coord_height
            if page_rec.coord_height and page_rec.coord_height > 0
            else 210.4
        )
        max_x = max((w.x or 0.0) + max(w.width or 0.0, 0.0) for w in boxed_words)
        max_y = max((w.y or 0.0) + max(w.height or 0.0, 0.0) for w in boxed_words)
        coord_w = max(coord_w, max_x, 1.0)
        coord_h = max(coord_h, max_y, 1.0)

        scale_x = page_width / coord_w
        scale_y = page_height / coord_h

        for line in _group_words_into_lines(boxed_words):
            for idx_in_line, word in enumerate(line):
                assert (
                    word.x is not None
                    and word.y is not None
                    and word.width is not None
                    and word.height is not None
                )
                draw_word = _encode_for_font(word.text.strip(), font_name)
                if not draw_word:
                    continue
                box_w = max(word.width * scale_x, 0.0)
                box_h = max(word.height * scale_y, 4.0)
                font_size = max(4.0, min(box_h * 0.85, 72.0))
                pdf_x = max(0.0, min(word.x * scale_x, max(page_width - 1.0, 0.0)))
                raw_pdf_y = page_height - (word.y + word.height) * scale_y
                pdf_y = max(0.0, min(raw_pdf_y, max(page_height - 1.0, 0.0)))

                text_obj = cvs.beginText()
                text_obj.setTextRenderMode(3)
                text_obj.setFont(font_name, font_size)
                text_obj.setTextOrigin(pdf_x, pdf_y)

                if box_w > 0.0:
                    raw_w = pdfmetrics.stringWidth(draw_word, font_name, font_size)
                    if raw_w > 0.0:
                        horiz_scale = max(10.0, min((box_w / raw_w) * 100.0, 400.0))
                        text_obj.setHorizScale(horiz_scale)

                suffix = " " if idx_in_line < len(line) - 1 else ""
                text_obj.textOut(draw_word + suffix)
                cvs.drawText(text_obj)
    else:
        raw_lines = [line.strip() for line in page_rec.text.splitlines() if line.strip()]
        if raw_lines:
            margin = min(36.0, page_width * 0.05, page_height * 0.05)
            usable_w = max(page_width - 2.0 * margin, 36.0)
            usable_h = max(page_height - 2.0 * margin, 12.0)
            line_step = min(16.0, usable_h / max(len(raw_lines), 1))
            font_size = max(4.0, min(line_step * 0.8, 12.0))

            for line_idx, raw_line in enumerate(raw_lines):
                draw_line = _encode_for_font(raw_line, font_name)
                pdf_y = max(margin, page_height - margin - (line_idx + 1) * line_step)
                text_obj = cvs.beginText()
                text_obj.setTextRenderMode(3)
                text_obj.setFont(font_name, font_size)
                text_obj.setTextOrigin(margin, pdf_y)

                raw_w = pdfmetrics.stringWidth(draw_line, font_name, font_size)
                if raw_w > usable_w and raw_w > 0.0:
                    text_obj.setHorizScale(max(10.0, (usable_w / raw_w) * 100.0))

                text_obj.textOut(draw_line)
                cvs.drawText(text_obj)

    cvs.showPage()
    cvs.save()
    buf.seek(0)
    return PdfReader(buf).pages[0]


def _apply_embedded_overlays(
    temp_pdf_path: Path,
    output_pdf_path: Path,
    embedded: dict[int, PageRecognition],
) -> None:
    """Merge invisible ReportLab text layers onto rendered PDF pages via pypdf."""
    writer = PdfWriter(clone_from=str(temp_pdf_path))
    for page_idx, page_rec in sorted(embedded.items()):
        page = writer.pages[page_idx]
        width = float(page.mediabox.width)
        height = float(page.mediabox.height)
        origin_x = float(page.mediabox.left)
        origin_y = float(page.mediabox.bottom)
        overlay = _build_invisible_text_overlay(
            page_rec,
            width,
            height,
            origin_x=origin_x,
            origin_y=origin_y,
        )
        page.merge_page(overlay)

    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with output_pdf_path.open("wb") as fh:
        writer.write(fh)


def _extract_fallback_page_texts(
    sidecar_path: Path,
    fallback_indices: list[int],
    out_reader: PdfReader,
) -> dict[int, str]:
    """Extract per-page Tesseract fallback text for mixed-notebook OCRmyPDF runs."""
    result: dict[int, str] = {}
    non_skipped_chunks: list[str] | None = None

    if sidecar_path.exists():
        raw_sidecar = sidecar_path.read_text(encoding="utf-8", errors="replace")
        chunks = raw_sidecar.split("\f")
        filtered = [chunk for chunk in chunks if not _OCR_SKIPPED_RE.match(chunk)]
        if filtered and filtered[-1] == "" and len(filtered) == len(fallback_indices) + 1:
            filtered.pop()
        if len(filtered) == len(fallback_indices):
            non_skipped_chunks = filtered

    for pos, page_idx in enumerate(fallback_indices):
        pdf_text = out_reader.pages[page_idx].extract_text() or ""
        if non_skipped_chunks is not None:
            candidate = non_skipped_chunks[pos]
            result[page_idx] = candidate if candidate.strip() else pdf_text
        else:
            result[page_idx] = pdf_text

    return result


def _recognize_strokes_image_with_tesseract(
    image_path: Path,
    *,
    page_index: int,
    languages: list[str],
    pagesegmode: int | None = None,
    oversample: int | None = None,
) -> PageRecognition:
    """Run Tesseract TSV directly on a background-stripped strokes-only PNG."""
    cmd = [
        "tesseract",
        str(image_path),
        "stdout",
        "-l",
        "+".join(languages),
    ]
    if pagesegmode is not None:
        cmd.extend(["--psm", str(pagesegmode)])
    if oversample is not None:
        cmd.extend(["--dpi", str(oversample)])
    cmd.append("tsv")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)

    coord_w: float | None = None
    coord_h: float | None = None
    words: list[RecognizedWord] = []
    lines_by_key: dict[tuple[str, str, str], list[str]] = {}
    line_order: list[tuple[str, str, str]] = []

    reader = csv.DictReader(io.StringIO(proc.stdout), delimiter="\t")
    for row in reader:
        level = (row.get("level") or "").strip()
        if level == "1":
            try:
                coord_w = float(row["width"])
                coord_h = float(row["height"])
            except (KeyError, TypeError, ValueError):
                pass
            continue

        if level != "5":
            continue
        word_text = (row.get("text") or "").strip()
        conf = (row.get("conf") or "").strip()
        if not word_text or conf == "-1":
            continue

        try:
            x = float(row["left"])
            y = float(row["top"])
            w = float(row["width"])
            h = float(row["height"])
        except (KeyError, TypeError, ValueError):
            x = y = w = h = None

        words.append(RecognizedWord(text=word_text, x=x, y=y, width=w, height=h))

        line_key = (
            row.get("block_num") or "0",
            row.get("par_num") or "0",
            row.get("line_num") or "0",
        )
        if line_key not in lines_by_key:
            lines_by_key[line_key] = []
            line_order.append(line_key)
        lines_by_key[line_key].append(word_text)

    page_text = "\n".join(" ".join(lines_by_key[key]) for key in line_order).strip()
    return PageRecognition(
        page_index=page_index,
        text=page_text,
        words=tuple(words),
        coord_width=coord_w,
        coord_height=coord_h,
    )


class OcrMyPdfEngine:
    """Purely local/offline OCR engine with Supernote embedded RTR overlay + Tesseract fallback."""

    def __init__(
        self,
        *,
        languages: list[str] | None = None,
        force_ocr: bool = False,
        deskew: bool = False,
        optimize: int = 1,
        jobs: int = 1,
        pagesegmode: int | None = None,
        oversample: int | None = None,
    ) -> None:
        self.languages = languages or ["eng"]
        self.force_ocr = force_ocr
        self.deskew = deskew
        self.optimize = optimize
        self.jobs = jobs
        self.pagesegmode = pagesegmode
        self.oversample = oversample

    def _extra_ocrmypdf_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self.pagesegmode is not None:
            kwargs["tesseract_pagesegmode"] = self.pagesegmode
        if self.oversample is not None:
            kwargs["oversample"] = self.oversample
        return kwargs

    def process(
        self,
        temp_pdf_path: Path,
        output_pdf_path: Path,
        output_txt_path: Path,
        *,
        embedded_pages: dict[int, PageRecognition] | None = None,
        strokes_only_images: dict[int, Path] | None = None,
        ocr_page_images: dict[int, Path] | None = None,
    ) -> OcrResult:
        _ = ocr_page_images
        if not temp_pdf_path.exists():
            raise FileNotFoundError(f"Temporary PDF not found: {temp_pdf_path}")

        src_reader = PdfReader(str(temp_pdf_path))
        expected_pages = len(src_reader.pages)
        if expected_pages <= 0:
            raise ValueError(f"Temporary PDF {temp_pdf_path} has 0 pages")

        output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        output_txt_path.parent.mkdir(parents=True, exist_ok=True)

        valid_embedded: dict[int, PageRecognition] = {
            idx: rec
            for idx, rec in (embedded_pages or {}).items()
            if 0 <= idx < expected_pages and rec.text.strip()
        }

        strokes_recognized: dict[int, PageRecognition] = {}
        for idx, img_path in sorted((strokes_only_images or {}).items()):
            if 0 <= idx < expected_pages and idx not in valid_embedded and img_path.exists():
                strokes_recognized[idx] = _recognize_strokes_image_with_tesseract(
                    img_path,
                    page_index=idx,
                    languages=self.languages,
                    pagesegmode=self.pagesegmode,
                    oversample=self.oversample,
                )

        pre_recognized: dict[int, PageRecognition] = {**valid_embedded, **strokes_recognized}
        embedded_count = len(valid_embedded)

        if not pre_recognized:
            return self._process_full_ocr(
                temp_pdf_path, output_pdf_path, output_txt_path, expected_pages
            )

        if len(pre_recognized) == expected_pages:
            return self._process_all_overlaid(
                temp_pdf_path,
                output_pdf_path,
                output_txt_path,
                expected_pages,
                pre_recognized,
                embedded_count=embedded_count,
                ocr_fallback_count=len(strokes_recognized),
            )

        return self._process_mixed_hybrid(
            temp_pdf_path,
            output_pdf_path,
            output_txt_path,
            expected_pages,
            pre_recognized,
            embedded_count=embedded_count,
        )

    def _process_full_ocr(
        self,
        temp_pdf_path: Path,
        output_pdf_path: Path,
        output_txt_path: Path,
        expected_pages: int,
    ) -> OcrResult:
        ocrmypdf.ocr(
            temp_pdf_path,
            output_pdf_path,
            sidecar=output_txt_path,
            language=self.languages,
            force_ocr=self.force_ocr,
            skip_text=not self.force_ocr,
            deskew=self.deskew,
            optimize=self.optimize,
            jobs=self.jobs,
            output_type="pdf",
            progress_bar=False,
            **self._extra_ocrmypdf_kwargs(),
        )

        out_reader = PdfReader(str(output_pdf_path))
        out_pages = len(out_reader.pages)
        if out_pages != expected_pages:
            raise RuntimeError(
                f"Searchable PDF page count mismatch: expected {expected_pages}, got {out_pages}"
            )

        extracted_pages = [(page.extract_text() or "") for page in out_reader.pages]

        raw_text = ""
        if output_txt_path.exists():
            sidecar_text = output_txt_path.read_text(encoding="utf-8", errors="replace")
            has_skipped_marker = any(
                _OCR_SKIPPED_RE.match(chunk) for chunk in sidecar_text.split("\f")
            )
            raw_text = "\n\n".join(extracted_pages) if has_skipped_marker else sidecar_text
        else:
            raw_text = "\n\n".join(extracted_pages)

        cleaned_text = _normalize_plain_text(raw_text)
        output_txt_path.write_text(cleaned_text, encoding="utf-8")

        return OcrResult(
            pdf_path=output_pdf_path,
            txt_path=output_txt_path,
            page_count=out_pages,
            extracted_chars=len(cleaned_text.strip()),
            embedded_text_pages=0,
            ocr_fallback_pages=out_pages,
        )

    def _process_all_overlaid(
        self,
        temp_pdf_path: Path,
        output_pdf_path: Path,
        output_txt_path: Path,
        expected_pages: int,
        recognized: dict[int, PageRecognition],
        *,
        embedded_count: int,
        ocr_fallback_count: int,
    ) -> OcrResult:
        non_empty_overlays = {idx: rec for idx, rec in recognized.items() if rec.text.strip()}
        _apply_embedded_overlays(temp_pdf_path, output_pdf_path, non_empty_overlays)

        out_reader = PdfReader(str(output_pdf_path))
        out_pages = len(out_reader.pages)
        if out_pages != expected_pages:
            raise RuntimeError(
                f"Searchable PDF page count mismatch: expected {expected_pages}, got {out_pages}"
            )

        # Verify embedded text layers are readable via pypdf
        _ = [(page.extract_text() or "") for page in out_reader.pages]

        page_texts = [
            _normalize_plain_text(recognized[idx].text).strip()
            for idx in range(expected_pages)
            if recognized[idx].text.strip()
        ]
        cleaned_text = _normalize_plain_text("\n\n".join(page_texts))
        output_txt_path.write_text(cleaned_text, encoding="utf-8")

        return OcrResult(
            pdf_path=output_pdf_path,
            txt_path=output_txt_path,
            page_count=out_pages,
            extracted_chars=len(cleaned_text.strip()),
            embedded_text_pages=embedded_count,
            ocr_fallback_pages=ocr_fallback_count,
        )

    def _process_mixed_hybrid(
        self,
        temp_pdf_path: Path,
        output_pdf_path: Path,
        output_txt_path: Path,
        expected_pages: int,
        pre_recognized: dict[int, PageRecognition],
        *,
        embedded_count: int,
    ) -> OcrResult:
        fallback_indices = [idx for idx in range(expected_pages) if idx not in pre_recognized]
        non_empty_overlays = {idx: rec for idx, rec in pre_recognized.items() if rec.text.strip()}

        with tempfile.TemporaryDirectory(
            prefix="sn_hybrid_", dir=str(output_pdf_path.parent)
        ) as work_str:
            work_dir = Path(work_str)
            overlaid_pdf = work_dir / "overlaid.pdf"
            sidecar_tmp = work_dir / "sidecar.txt"

            _apply_embedded_overlays(temp_pdf_path, overlaid_pdf, non_empty_overlays)

            ocrmypdf.ocr(
                overlaid_pdf,
                output_pdf_path,
                sidecar=sidecar_tmp,
                language=self.languages,
                skip_text=True,
                force_ocr=False,
                deskew=self.deskew,
                optimize=self.optimize,
                jobs=self.jobs,
                output_type="pdf",
                progress_bar=False,
                **self._extra_ocrmypdf_kwargs(),
            )

            out_reader = PdfReader(str(output_pdf_path))
            out_pages = len(out_reader.pages)
            if out_pages != expected_pages:
                raise RuntimeError(
                    f"Searchable PDF page count mismatch: expected {expected_pages}, "
                    f"got {out_pages}"
                )

            fallback_texts = _extract_fallback_page_texts(
                sidecar_tmp, fallback_indices, out_reader
            )

        ordered_parts: list[str] = []
        for idx in range(expected_pages):
            raw_page_text = (
                pre_recognized[idx].text if idx in pre_recognized else fallback_texts.get(idx, "")
            )
            normalized_page = _normalize_plain_text(raw_page_text).strip()
            if normalized_page:
                ordered_parts.append(normalized_page)

        cleaned_text = _normalize_plain_text("\n\n".join(ordered_parts))
        output_txt_path.write_text(cleaned_text, encoding="utf-8")

        return OcrResult(
            pdf_path=output_pdf_path,
            txt_path=output_txt_path,
            page_count=out_pages,
            extracted_chars=len(cleaned_text.strip()),
            embedded_text_pages=embedded_count,
            ocr_fallback_pages=expected_pages - embedded_count,
        )


def _clean_llm_ocr_output(raw: str) -> str:
    """Strip inline <think> blocks, accidental outer markdown fences, and outer whitespace."""
    cleaned = _THINK_BLOCK_RE.sub("", raw)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    stripped = cleaned.strip()
    match = _FENCE_RE.match(stripped)
    if match:
        stripped = match.group(1).strip()
    return stripped


def _render_pdf_page_to_png(
    pdf_path: Path,
    page_index: int,
    out_png: Path,
    *,
    dpi: int = 200,
) -> Path:
    """Render a single 0-based PDF page to PNG via Ghostscript when no pre-rendered PNG exists."""
    page_num = page_index + 1
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "gs",
        "-q",
        "-dNOPAUSE",
        "-dBATCH",
        "-sDEVICE=png16m",
        f"-r{dpi}",
        f"-dFirstPage={page_num}",
        f"-dLastPage={page_num}",
        f"-sOutputFile={out_png}",
        str(pdf_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    if not out_png.exists():
        raise RuntimeError(f"Ghostscript failed to render page {page_num} of {pdf_path.name}")
    return out_png


def _ollama_model_matches(requested: str, available_names: set[str]) -> bool:
    if requested in available_names:
        return True
    if ":" not in requested and f"{requested}:latest" in available_names:
        return True
    return False


def check_ollama_ready(
    base_url: str,
    model: str,
    *,
    timeout_seconds: float = 5.0,
) -> tuple[bool, str]:
    """Verify Ollama is reachable and the configured vision model is available."""
    url = f"{base_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return False, f"Cannot reach Ollama at {base_url}: {exc}"

    models_raw = data.get("models") if isinstance(data, dict) else None
    available: set[str] = set()
    if isinstance(models_raw, list):
        for entry in models_raw:
            if isinstance(entry, dict):
                for key in ("name", "model"):
                    val = entry.get(key)
                    if isinstance(val, str) and val.strip():
                        available.add(val.strip())

    if not _ollama_model_matches(model, available):
        return (
            False,
            f"Ollama model {model!r} is not installed at {base_url}. "
            f"Run: ollama pull {model}",
        )
    return True, f"Ollama ready ({model} at {base_url})"


class OllamaVisionOcrEngine:
    """Local offline OCR engine prioritizing Supernote RTR text with Ollama Vision LLM fallback.

    Failure semantics:
    - If Ollama fails on any non-RTR page (unreachable, missing model, timeout, HTTP/JSON error),
      this engine raises before creating output_pdf_path or output_txt_path so the pipeline records
      the file as FAILED, cleans up its temporary directory, and continues with the next item.
    - Never falls back silently to Tesseract.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5vl:7b",
        think: bool = False,
        timeout_seconds: float = 180.0,
        prompt: str = DEFAULT_OLLAMA_OCR_PROMPT,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.think = think
        self.timeout_seconds = timeout_seconds
        self.prompt = prompt
        self._send_think = True
        self._request_lock = threading.Lock()

    def _post_generate(self, payload_obj: dict[str, Any]) -> str:
        payload = json.dumps(payload_obj).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            return resp.read().decode("utf-8")

    def _transcribe_image(self, image_path: Path) -> str:
        img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        base_payload: dict[str, Any] = {
            "model": self.model,
            "prompt": self.prompt,
            "images": [img_b64],
            "stream": False,
            "options": {"temperature": 0},
        }

        with self._request_lock:
            include_think = self._send_think
            payload_obj = (
                {**base_payload, "think": self.think} if include_think else dict(base_payload)
            )
            try:
                raw_body = self._post_generate(payload_obj)
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
                # Legacy Ollama servers may reject even "think": false on non-thinking models.
                if (
                    include_think
                    and self.think is False
                    and exc.code == 400
                    and "does not support thinking" in err_body.lower()
                ):
                    logger.info(
                        "Ollama server rejected think=false for %s; retrying without think field",
                        self.model,
                    )
                    self._send_think = False
                    try:
                        raw_body = self._post_generate(dict(base_payload))
                    except urllib.error.HTTPError as retry_exc:
                        retry_body = ""
                        try:
                            retry_body = retry_exc.read().decode("utf-8", errors="replace").strip()
                        except Exception:
                            pass
                        raise RuntimeError(
                            f"Ollama HTTP {retry_exc.code} from {self.base_url}: "
                            f"{retry_body or retry_exc.reason}"
                        ) from retry_exc
                    except (urllib.error.URLError, TimeoutError, OSError) as retry_exc:
                        raise RuntimeError(
                            f"Ollama request failed at {self.base_url} (model={self.model}): "
                            f"{retry_exc}"
                        ) from retry_exc
                elif exc.code == 404 or "not found" in err_body.lower():
                    raise RuntimeError(
                        f"Ollama model {self.model!r} not found at {self.base_url}. "
                        f"Pull it with: ollama pull {self.model}"
                    ) from exc
                else:
                    raise RuntimeError(
                        f"Ollama HTTP {exc.code} from {self.base_url}: {err_body or exc.reason}"
                    ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise RuntimeError(
                    f"Ollama request failed at {self.base_url} (model={self.model}): {exc}"
                ) from exc

        try:
            data = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Ollama returned invalid JSON: {exc}") from exc

        if not isinstance(data, dict):
            raise RuntimeError("Ollama returned unexpected non-object JSON payload")
        if data.get("error"):
            raise RuntimeError(f"Ollama error: {data['error']}")

        response_text = data.get("response")
        if not isinstance(response_text, str):
            raise RuntimeError("Ollama response missing 'response' text field")
        return _clean_llm_ocr_output(response_text)

    def process(
        self,
        temp_pdf_path: Path,
        output_pdf_path: Path,
        output_txt_path: Path,
        *,
        embedded_pages: dict[int, PageRecognition] | None = None,
        strokes_only_images: dict[int, Path] | None = None,
        ocr_page_images: dict[int, Path] | None = None,
    ) -> OcrResult:
        if not temp_pdf_path.exists():
            raise FileNotFoundError(f"Temporary PDF not found: {temp_pdf_path}")

        src_reader = PdfReader(str(temp_pdf_path))
        expected_pages = len(src_reader.pages)
        if expected_pages <= 0:
            raise ValueError(f"Temporary PDF {temp_pdf_path} has 0 pages")

        valid_embedded: dict[int, PageRecognition] = {
            idx: rec
            for idx, rec in (embedded_pages or {}).items()
            if 0 <= idx < expected_pages and rec.text.strip()
        }

        provided_images: dict[int, Path] = {}
        for source_map in (ocr_page_images, strokes_only_images):
            for idx, img_path in (source_map or {}).items():
                if 0 <= idx < expected_pages and img_path.exists():
                    provided_images.setdefault(idx, img_path)

        fallback_indices = [idx for idx in range(expected_pages) if idx not in valid_embedded]
        ollama_recognized: dict[int, PageRecognition] = {}

        if fallback_indices:
            with tempfile.TemporaryDirectory(
                prefix="sn_ollama_", dir=str(temp_pdf_path.parent)
            ) as work_str:
                work_dir = Path(work_str)
                for idx in fallback_indices:
                    img_path = provided_images.get(idx)
                    if img_path is None:
                        img_path = _render_pdf_page_to_png(
                            temp_pdf_path, idx, work_dir / f"page_{idx:04d}.png"
                        )
                    page_text = self._transcribe_image(img_path)
                    ollama_recognized[idx] = PageRecognition(
                        page_index=idx,
                        text=page_text,
                    )

        # Only create output files after all pages have succeeded cleanly.
        output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        output_txt_path.parent.mkdir(parents=True, exist_ok=True)

        all_recognized: dict[int, PageRecognition] = {**valid_embedded, **ollama_recognized}
        non_empty_overlays = {
            idx: rec for idx, rec in all_recognized.items() if rec.text.strip()
        }
        _apply_embedded_overlays(temp_pdf_path, output_pdf_path, non_empty_overlays)

        out_reader = PdfReader(str(output_pdf_path))
        out_pages = len(out_reader.pages)
        if out_pages != expected_pages:
            raise RuntimeError(
                f"Searchable PDF page count mismatch: expected {expected_pages}, got {out_pages}"
            )
        _ = [(page.extract_text() or "") for page in out_reader.pages]

        page_texts = [
            _normalize_plain_text(all_recognized[idx].text).strip()
            for idx in range(expected_pages)
            if idx in all_recognized and all_recognized[idx].text.strip()
        ]
        cleaned_text = _normalize_plain_text("\n\n".join(page_texts))
        output_txt_path.write_text(cleaned_text, encoding="utf-8")

        return OcrResult(
            pdf_path=output_pdf_path,
            txt_path=output_txt_path,
            page_count=out_pages,
            extracted_chars=len(cleaned_text.strip()),
            embedded_text_pages=len(valid_embedded),
            ocr_fallback_pages=len(fallback_indices),
        )
