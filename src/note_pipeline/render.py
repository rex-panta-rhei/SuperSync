"""Supernote .note to temporary PDF renderer using supernotelib."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import supernotelib as sn
from pypdf import PdfReader

from note_pipeline.models import RenderResult


class NoteRenderer(Protocol):
    """Protocol for converting a .note file into a temporary PDF."""

    def render_to_pdf(self, note_path: Path, temp_pdf_path: Path) -> RenderResult: ...


class SupernoteRenderer:
    """Renders Supernote .note files to temporary PDFs locally via supernotelib."""

    def __init__(self, *, vectorize: bool = True, enable_links: bool = False) -> None:
        self.vectorize = vectorize
        self.enable_links = enable_links

    def render_to_pdf(self, note_path: Path, temp_pdf_path: Path) -> RenderResult:
        if not note_path.exists():
            raise FileNotFoundError(f"Source .note file not found: {note_path}")

        notebook = sn.load_notebook(str(note_path))
        total_pages = notebook.get_total_pages()
        if total_pages <= 0:
            raise ValueError(f"Supernote notebook {note_path.name} contains 0 pages")

        converter = sn.converter.PdfConverter(notebook)
        pdf_bytes = converter.convert(
            -1,
            vectorize=self.vectorize,
            enable_link=self.enable_links,
        )
        if not pdf_bytes:
            raise ValueError(f"supernotelib produced empty PDF bytes for {note_path.name}")

        temp_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        temp_pdf_path.write_bytes(pdf_bytes)

        reader = PdfReader(str(temp_pdf_path))
        page_count = len(reader.pages)
        if page_count <= 0:
            raise ValueError(f"Rendered temporary PDF has 0 pages for {note_path.name}")

        return RenderResult(temp_pdf_path=temp_pdf_path, page_count=page_count)
