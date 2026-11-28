"""Tests for SupernoteRenderer and real offline OcrMyPdfEngine (Tesseract)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pypdf import PdfReader

from note_pipeline.ocr import OcrMyPdfEngine
from note_pipeline.render import SupernoteRenderer
from tests.conftest import make_image_only_pdf


def test_real_ocrmypdf_extracts_text_and_builds_searchable_pdf(tmp_path: Path) -> None:
    temp_pdf = tmp_path / "temp_render.pdf"
    out_pdf = tmp_path / "searchable.pdf"
    out_txt = tmp_path / "searchable.txt"

    make_image_only_pdf(["SUPERNOTE OFFLINE OCR", "MEETING NOTES 2026"], temp_pdf)

    # Confirm the input temporary PDF has NO text layer before OCR
    before_reader = PdfReader(str(temp_pdf))
    assert len(before_reader.pages) == 1
    assert (before_reader.pages[0].extract_text() or "").strip() == ""

    engine = OcrMyPdfEngine(languages=["eng"], force_ocr=True, deskew=False, optimize=1, jobs=1)
    result = engine.process(temp_pdf, out_pdf, out_txt)

    assert result.page_count == 1
    assert result.extracted_chars > 10
    assert out_pdf.exists()
    assert out_txt.exists()

    txt_content = out_txt.read_text(encoding="utf-8").upper()
    assert "SUPERNOTE" in txt_content
    assert "2026" in txt_content

    # Confirm the final PDF contains an embedded searchable text layer
    after_reader = PdfReader(str(out_pdf))
    assert len(after_reader.pages) == 1
    embedded = (after_reader.pages[0].extract_text() or "").upper()
    assert "SUPERNOTE" in embedded
    assert "2026" in embedded


def test_supernote_renderer_invokes_supernotelib_and_validates_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_pdf = tmp_path / "fixture.pdf"
    make_image_only_pdf(["HELLO SUPERNOTE"], sample_pdf)
    pdf_bytes = sample_pdf.read_bytes()

    note_file = tmp_path / "Sample.note"
    note_file.write_bytes(b"SN_NOTE_DATA")

    fake_notebook = MagicMock()
    fake_notebook.get_total_pages.return_value = 1

    fake_converter = MagicMock()
    fake_converter.convert.return_value = pdf_bytes

    import supernotelib as sn

    monkeypatch.setattr(sn, "load_notebook", lambda path: fake_notebook)
    monkeypatch.setattr(sn.converter, "PdfConverter", lambda nb: fake_converter)

    renderer = SupernoteRenderer(vectorize=True, enable_links=False)
    out_temp_pdf = tmp_path / "rendered.pdf"
    res = renderer.render_to_pdf(note_file, out_temp_pdf)

    assert res.page_count == 1
    assert out_temp_pdf.exists()
    fake_converter.convert.assert_called_once_with(-1, vectorize=True, enable_link=False)


def test_supernote_renderer_rejects_zero_page_notebook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    note_file = tmp_path / "Empty.note"
    note_file.write_bytes(b"EMPTY")

    fake_notebook = MagicMock()
    fake_notebook.get_total_pages.return_value = 0

    import supernotelib as sn

    monkeypatch.setattr(sn, "load_notebook", lambda path: fake_notebook)

    renderer = SupernoteRenderer()
    with pytest.raises(ValueError, match="0 pages"):
        renderer.render_to_pdf(note_file, tmp_path / "out.pdf")
