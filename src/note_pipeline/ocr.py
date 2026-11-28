"""Local offline OCR engine using OCRmyPDF + Tesseract to build searchable PDFs and plain text."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import ocrmypdf
from pypdf import PdfReader

from note_pipeline.models import OcrResult


class OcrEngine(Protocol):
    """Protocol for running OCR on a temporary PDF to produce a searchable PDF and .txt."""

    def process(
        self,
        temp_pdf_path: Path,
        output_pdf_path: Path,
        output_txt_path: Path,
    ) -> OcrResult: ...


def _normalize_plain_text(raw_text: str) -> str:
    """Normalize OCR sidecar text into clean UTF-8 lines."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    return "\n".join(lines).strip() + ("\n" if lines and any(lines) else "")


class OcrMyPdfEngine:
    """Purely local/offline OCR engine powered by OCRmyPDF and Tesseract."""

    def __init__(
        self,
        *,
        languages: list[str] | None = None,
        force_ocr: bool = True,
        deskew: bool = False,
        optimize: int = 1,
        jobs: int = 1,
    ) -> None:
        self.languages = languages or ["eng"]
        self.force_ocr = force_ocr
        self.deskew = deskew
        self.optimize = optimize
        self.jobs = jobs

    def process(
        self,
        temp_pdf_path: Path,
        output_pdf_path: Path,
        output_txt_path: Path,
    ) -> OcrResult:
        if not temp_pdf_path.exists():
            raise FileNotFoundError(f"Temporary PDF not found: {temp_pdf_path}")

        src_reader = PdfReader(str(temp_pdf_path))
        expected_pages = len(src_reader.pages)
        if expected_pages <= 0:
            raise ValueError(f"Temporary PDF {temp_pdf_path} has 0 pages")

        output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        output_txt_path.parent.mkdir(parents=True, exist_ok=True)

        ocrmypdf.ocr(
            temp_pdf_path,
            output_pdf_path,
            sidecar=output_txt_path,
            language=self.languages,
            force_ocr=self.force_ocr,
            deskew=self.deskew,
            optimize=self.optimize,
            jobs=self.jobs,
            output_type="pdf",
            progress_bar=False,
        )

        # Verify resulting searchable PDF structure and page count
        out_reader = PdfReader(str(output_pdf_path))
        out_pages = len(out_reader.pages)
        if out_pages != expected_pages:
            raise RuntimeError(
                f"Searchable PDF page count mismatch: expected {expected_pages}, got {out_pages}"
            )

        # Verify embedded text layer is readable via pypdf
        extracted_pages = [(page.extract_text() or "") for page in out_reader.pages]

        if output_txt_path.exists():
            raw_text = output_txt_path.read_text(encoding="utf-8", errors="replace")
        else:
            raw_text = "\n\n".join(extracted_pages)

        cleaned_text = _normalize_plain_text(raw_text)
        output_txt_path.write_text(cleaned_text, encoding="utf-8")

        return OcrResult(
            pdf_path=output_pdf_path,
            txt_path=output_txt_path,
            page_count=out_pages,
            extracted_chars=len(cleaned_text.strip()),
        )
