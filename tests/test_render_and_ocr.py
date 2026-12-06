"""Tests for SupernoteRenderer, RTR text extraction, and hybrid OcrMyPdfEngine (Tesseract)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import MagicMock

import ocrmypdf
import pytest
from pypdf import PdfReader, PdfWriter

from note_pipeline.models import PageRecognition, RecognizedWord
from note_pipeline.ocr import OcrMyPdfEngine
from note_pipeline.render import SupernoteRenderer
from tests.conftest import make_image_only_pdf


def _make_multipage_image_pdf(page_lines: list[list[str]], out_path: Path) -> None:
    writer = PdfWriter()
    for idx, lines in enumerate(page_lines):
        part_path = out_path.parent / f"{out_path.stem}_part_{idx}.pdf"
        make_image_only_pdf(lines, part_path)
        writer.append(str(part_path))
        part_path.unlink()
    with out_path.open("wb") as fh:
        writer.write(fh)


def _encode_jiix(payload: dict) -> bytes:
    return base64.b64encode(json.dumps(payload).encode("utf-8"))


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
    assert result.embedded_text_pages == 0
    assert result.ocr_fallback_pages == 1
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
    assert res.embedded_pages == {}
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


def test_supernote_renderer_extracts_embedded_rtr_pages_and_bboxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import supernotelib as sn

    sample_pdf = tmp_path / "three_pages.pdf"
    _make_multipage_image_pdf([["P1"], ["P2"], ["P3"]], sample_pdf)
    pdf_bytes = sample_pdf.read_bytes()

    note_file = tmp_path / "RtrNotebook.note"
    note_file.write_bytes(b"SN_RTR_NOTE")

    jiix_p0 = _encode_jiix(
        {
            "type": "Text",
            "elements": [
                {
                    "type": "Text",
                    "label": "Second line",
                    "words": [
                        {
                            "label": "Second",
                            "bounding-box": {"x": 15.0, "y": 40.0, "width": 25.0, "height": 8.0},
                        },
                        {"label": " "},
                        {
                            "label": "line",
                            "bounding-box": {"x": 42.0, "y": 40.0, "width": 16.0, "height": 8.0},
                        },
                    ],
                },
                {
                    "type": "Text",
                    "label": "First line",
                    "words": [
                        {
                            "label": "First",
                            "bounding-box": {"x": 15.0, "y": 20.0, "width": 20.0, "height": 8.0},
                        },
                        {
                            "label": "line",
                            "bounding-box": {"x": 38.0, "y": 20.0, "width": 16.0, "height": 8.0},
                        },
                    ],
                },
            ],
        }
    )
    jiix_p2 = _encode_jiix(
        {
            "type": "Text",
            "elements": [
                {
                    "type": "Text",
                    "label": "Landscape note",
                    "words": [
                        {
                            "label": "Landscape",
                            "bounding-box": {"x": 20.0, "y": 30.0, "width": 40.0, "height": 10.0},
                        },
                        {
                            "label": "note",
                            "bounding-box": {"x": 65.0, "y": 30.0, "width": 22.0, "height": 10.0},
                        },
                    ],
                }
            ],
        }
    )

    page0 = MagicMock()
    page0.get_recogn_status.return_value = sn.fileformat.Page.RECOGNSTATUS_DONE
    page0.get_recogn_text.return_value = jiix_p0
    page0.get_orientation.return_value = sn.fileformat.Page.ORIENTATION_VERTICAL

    page1 = MagicMock()
    page1.get_recogn_status.return_value = sn.fileformat.Page.RECOGNSTATUS_RUNNING
    page1.get_recogn_text.return_value = None
    page1.get_orientation.return_value = sn.fileformat.Page.ORIENTATION_VERTICAL

    page2 = MagicMock()
    page2.get_recogn_status.return_value = sn.fileformat.Page.RECOGNSTATUS_DONE
    page2.get_recogn_text.return_value = jiix_p2
    page2.get_orientation.return_value = sn.fileformat.Page.ORIENTATION_HORIZONTAL

    pages = [page0, page1, page2]
    fake_metadata = MagicMock()
    fake_metadata.header = {"APPLY_EQUIPMENT": "N5"}

    fake_notebook = MagicMock()
    fake_notebook.is_realtime_recognition.return_value = True
    fake_notebook.get_total_pages.return_value = 3
    fake_notebook.get_page.side_effect = lambda idx: pages[idx]
    fake_notebook.get_metadata.return_value = fake_metadata

    fake_pdf_converter = MagicMock()
    fake_pdf_converter.convert.return_value = pdf_bytes

    monkeypatch.setattr(sn, "load_notebook", lambda path: fake_notebook)
    monkeypatch.setattr(sn.converter, "PdfConverter", lambda nb: fake_pdf_converter)

    # Enabled (default) extracts pages 0 and 2, skips page 1 (RECOGNSTATUS_RUNNING)
    renderer = SupernoteRenderer(use_embedded_recognition=True)
    res = renderer.render_to_pdf(note_file, tmp_path / "rendered_on.pdf")

    assert res.page_count == 3
    assert set(res.embedded_pages.keys()) == {0, 2}
    assert res.embedded_pages[0].text == "First line\nSecond line"
    assert [w.text for w in res.embedded_pages[0].words] == ["First", "line", "Second", "line"]
    assert res.embedded_pages[0].coord_width == pytest.approx(162.6)
    assert res.embedded_pages[0].coord_height == pytest.approx(216.7)
    # Page 2 is horizontal so physical width/height swap
    assert res.embedded_pages[2].text == "Landscape note"
    assert res.embedded_pages[2].coord_width == pytest.approx(216.7)
    assert res.embedded_pages[2].coord_height == pytest.approx(162.6)

    # Disabled skips embedded recognition extraction entirely
    renderer_off = SupernoteRenderer(use_embedded_recognition=False)
    res_off = renderer_off.render_to_pdf(note_file, tmp_path / "rendered_off.pdf")
    assert res_off.embedded_pages == {}


def test_supernote_renderer_handles_standard_note_and_malformed_recogn_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import supernotelib as sn

    sample_pdf = tmp_path / "two_pages.pdf"
    _make_multipage_image_pdf([["STD1"], ["STD2"]], sample_pdf)
    pdf_bytes = sample_pdf.read_bytes()

    note_file = tmp_path / "Malformed.note"
    note_file.write_bytes(b"SN_DATA")

    page0 = MagicMock()
    page0.get_recogn_status.side_effect = TypeError("missing RECOGNSTATUS")

    page1 = MagicMock()
    page1.get_recogn_status.return_value = sn.fileformat.Page.RECOGNSTATUS_DONE
    page1.get_recogn_text.return_value = b"not-valid-base64-or-json!!!"
    page1.get_orientation.return_value = sn.fileformat.Page.ORIENTATION_VERTICAL

    pages = [page0, page1]
    fake_notebook = MagicMock()
    fake_notebook.is_realtime_recognition.return_value = True
    fake_notebook.get_total_pages.return_value = 2
    fake_notebook.get_page.side_effect = lambda idx: pages[idx]
    fake_notebook.get_metadata.return_value = MagicMock(header={})

    fake_pdf_converter = MagicMock()
    fake_pdf_converter.convert.return_value = pdf_bytes

    monkeypatch.setattr(sn, "load_notebook", lambda path: fake_notebook)
    monkeypatch.setattr(sn.converter, "PdfConverter", lambda nb: fake_pdf_converter)

    renderer = SupernoteRenderer(use_embedded_recognition=True)
    res = renderer.render_to_pdf(note_file, tmp_path / "rendered.pdf")
    assert res.page_count == 2
    assert res.embedded_pages == {}

    # Standard .note (is_realtime_recognition() == False)
    fake_notebook.is_realtime_recognition.return_value = False
    res_std = renderer.render_to_pdf(note_file, tmp_path / "rendered_std.pdf")
    assert res_std.embedded_pages == {}


def test_hybrid_all_embedded_skips_ocrmypdf_and_overlays_invisible_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp_pdf = tmp_path / "rtr_all.pdf"
    out_pdf = tmp_path / "out.pdf"
    out_txt = tmp_path / "out.txt"
    _make_multipage_image_pdf([["STROKE IMAGE ONE"], ["STROKE IMAGE TWO"]], temp_pdf)

    def _forbid_ocr(*args, **kwargs):
        raise AssertionError("ocrmypdf.ocr must NOT be called when all pages have embedded text")

    monkeypatch.setattr(ocrmypdf, "ocr", _forbid_ocr)

    embedded_pages = {
        0: PageRecognition(
            page_index=0,
            text="Quarterly review — café\nShipped v2",
            words=(
                RecognizedWord("Quarterly", 12.0, 20.0, 35.0, 8.0),
                RecognizedWord("review", 50.0, 20.5, 24.0, 8.0),
                RecognizedWord("—", 76.0, 20.0, 6.0, 8.0),
                RecognizedWord("café", 84.0, 20.0, 18.0, 8.0),
                RecognizedWord("Shipped", 12.0, 36.0, 28.0, 8.0),
                RecognizedWord("v2", 43.0, 36.0, 10.0, 8.0),
            ),
            coord_width=157.8,
            coord_height=210.4,
        ),
        1: PageRecognition(
            page_index=1,
            text="Plain text page without bounding boxes\nLine two",
            words=(),
        ),
    }

    engine = OcrMyPdfEngine(languages=["eng"], force_ocr=True)
    result = engine.process(temp_pdf, out_pdf, out_txt, embedded_pages=embedded_pages)

    assert result.page_count == 2
    assert result.embedded_text_pages == 2
    assert result.ocr_fallback_pages == 0
    assert out_pdf.exists()
    assert out_txt.exists()

    txt_content = out_txt.read_text(encoding="utf-8")
    assert txt_content == (
        "Quarterly review — café\nShipped v2\n\nPlain text page without bounding boxes\nLine two\n"
    )

    reader = PdfReader(str(out_pdf))
    assert len(reader.pages) == 2
    p0_text = reader.pages[0].extract_text() or ""
    p1_text = reader.pages[1].extract_text() or ""
    assert "Quarterly" in p0_text
    assert "café" in p0_text
    assert "Shipped" in p0_text
    assert "Plain text page without bounding boxes" in p1_text

    # Confirm PDF content stream sets invisible text rendering mode (3 Tr)
    p0_contents = reader.pages[0].get_contents()
    assert p0_contents is not None
    raw_stream = p0_contents.get_data()
    assert b"3 Tr" in raw_stream


def test_hybrid_mixed_notebook_uses_skip_text_and_combines_pages_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp_pdf = tmp_path / "mixed_3p.pdf"
    out_pdf = tmp_path / "mixed_out.pdf"
    out_txt = tmp_path / "mixed_out.txt"

    _make_multipage_image_pdf(
        [
            ["IGNORED RASTER ONE"],
            ["IGNORED RASTER TWO"],
            ["FALLBACK TESSERACT 2026"],
        ],
        temp_pdf,
    )

    captured_kwargs: list[dict] = []
    real_ocr = ocrmypdf.ocr

    def _spy_ocr(*args, **kwargs):
        captured_kwargs.append(dict(kwargs))
        return real_ocr(*args, **kwargs)

    monkeypatch.setattr(ocrmypdf, "ocr", _spy_ocr)

    # Pages 0 and 1 have embedded Supernote text (consecutive pages test sidecar range skip!);
    # Page 2 has no embedded text and must fall back to Tesseract.
    embedded_pages = {
        0: PageRecognition(
            page_index=0,
            text="Embedded Page One: Project Horizon",
            words=(
                RecognizedWord("Embedded", 10.0, 20.0, 32.0, 8.0),
                RecognizedWord("Page", 45.0, 20.0, 18.0, 8.0),
                RecognizedWord("One:", 65.0, 20.0, 16.0, 8.0),
                RecognizedWord("Project", 84.0, 20.0, 25.0, 8.0),
                RecognizedWord("Horizon", 112.0, 20.0, 28.0, 8.0),
            ),
            coord_width=157.8,
            coord_height=210.4,
        ),
        1: PageRecognition(
            page_index=1,
            text="Embedded Page Two: Action Items",
            words=(),
        ),
    }

    engine = OcrMyPdfEngine(languages=["eng"], force_ocr=True, deskew=False, optimize=1, jobs=1)
    result = engine.process(temp_pdf, out_pdf, out_txt, embedded_pages=embedded_pages)

    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["skip_text"] is True
    assert captured_kwargs[0]["force_ocr"] is False

    assert result.page_count == 3
    assert result.embedded_text_pages == 2
    assert result.ocr_fallback_pages == 1

    txt = out_txt.read_text(encoding="utf-8")
    assert "[OCR skipped" not in txt
    idx_p0 = txt.index("Embedded Page One: Project Horizon")
    idx_p1 = txt.index("Embedded Page Two: Action Items")
    idx_p2 = txt.upper().index("FALLBACK")
    assert idx_p0 < idx_p1 < idx_p2
    assert "2026" in txt[idx_p2:]

    reader = PdfReader(str(out_pdf))
    assert len(reader.pages) == 3
    p0_pdf_txt = reader.pages[0].extract_text() or ""
    p1_pdf_txt = reader.pages[1].extract_text() or ""
    p2_pdf_txt = (reader.pages[2].extract_text() or "").upper()
    assert "Horizon" in p0_pdf_txt
    assert "IGNORED" not in p0_pdf_txt.upper()
    assert "Action Items" in p1_pdf_txt
    assert "FALLBACK" in p2_pdf_txt
    assert "2026" in p2_pdf_txt


def test_default_force_ocr_false_preserves_vectors_and_forwards_psm_and_oversample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    vec_pdf = tmp_path / "vector_only.pdf"
    cvs = canvas.Canvas(str(vec_pdf), pagesize=A4)
    cvs.setLineWidth(2)
    cvs.line(80, 700, 420, 700)
    cvs.showPage()
    cvs.save()

    captured_kwargs: list[dict] = []
    real_ocr = ocrmypdf.ocr

    def _spy_ocr(*args, **kwargs):
        captured_kwargs.append(dict(kwargs))
        return real_ocr(*args, **kwargs)

    monkeypatch.setattr(ocrmypdf, "ocr", _spy_ocr)

    out_pdf = tmp_path / "vector_out.pdf"
    out_txt = tmp_path / "vector_out.txt"
    engine = OcrMyPdfEngine(
        languages=["eng"],
        pagesegmode=6,
        oversample=300,
    )
    assert engine.force_ocr is False
    result = engine.process(vec_pdf, out_pdf, out_txt)

    assert result.page_count == 1
    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["force_ocr"] is False
    assert captured_kwargs[0]["skip_text"] is True
    assert captured_kwargs[0]["tesseract_pagesegmode"] == 6
    assert captured_kwargs[0]["oversample"] == 300

    # Output vector PDF must NOT have been rasterized into an embedded bitmap image
    out_reader = PdfReader(str(out_pdf))
    assert len(out_reader.pages) == 1
    assert len(out_reader.pages[0].images) == 0


def test_supernote_renderer_strips_background_only_for_non_rtr_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import supernotelib as sn
    from PIL import Image

    sample_pdf = tmp_path / "two_pages.pdf"
    _make_multipage_image_pdf([["P0"], ["P1"]], sample_pdf)
    pdf_bytes = sample_pdf.read_bytes()

    note_file = tmp_path / "MixedBg.note"
    note_file.write_bytes(b"SN_NOTE")

    jiix_p0 = _encode_jiix(
        {
            "type": "Text",
            "elements": [{"type": "Text", "label": "Embedded page zero"}],
        }
    )

    page0 = MagicMock()
    page0.get_recogn_status.return_value = sn.fileformat.Page.RECOGNSTATUS_DONE
    page0.get_recogn_text.return_value = jiix_p0
    page0.get_orientation.return_value = sn.fileformat.Page.ORIENTATION_VERTICAL

    page1 = MagicMock()
    page1.get_recogn_status.return_value = sn.fileformat.Page.RECOGNSTATUS_NONE
    page1.get_recogn_text.return_value = None
    page1.get_orientation.return_value = sn.fileformat.Page.ORIENTATION_VERTICAL

    pages = [page0, page1]
    fake_notebook = MagicMock()
    fake_notebook.is_realtime_recognition.return_value = True
    fake_notebook.get_total_pages.return_value = 2
    fake_notebook.get_page.side_effect = lambda idx: pages[idx]
    fake_notebook.get_metadata.return_value = MagicMock(header={})

    fake_pdf_converter = MagicMock()
    fake_pdf_converter.convert.return_value = pdf_bytes

    # Transparent RGBA strokes image returned by ImageConverter when BGLAYER is INVISIBLE
    transparent_img = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
    transparent_img.putpixel((10, 10), (0, 0, 0, 255))

    img_convert_calls: list[tuple[int, dict | None]] = []

    class _FakeImgConverter:
        def __init__(self, nb):
            pass

        def convert(self, page_num: int, visibility_overlay=None):
            img_convert_calls.append((page_num, visibility_overlay))
            return transparent_img

    monkeypatch.setattr(sn, "load_notebook", lambda path: fake_notebook)
    monkeypatch.setattr(sn.converter, "PdfConverter", lambda nb: fake_pdf_converter)
    monkeypatch.setattr(sn.converter, "ImageConverter", _FakeImgConverter)

    renderer = SupernoteRenderer(
        use_embedded_recognition=True,
        strip_background_for_ocr=True,
    )
    res = renderer.render_to_pdf(note_file, tmp_path / "rendered.pdf")

    assert set(res.embedded_pages.keys()) == {0}
    assert set(res.strokes_only_images.keys()) == {1}
    assert len(img_convert_calls) == 1
    assert img_convert_calls[0][0] == 1
    assert img_convert_calls[0][1] == {"BGLAYER": sn.converter.VisibilityOverlay.INVISIBLE}

    saved = Image.open(res.strokes_only_images[1])
    assert saved.mode == "RGB"
    # Transparent pixel became solid white; ink pixel stayed black
    assert saved.getpixel((0, 0)) == (255, 255, 255)
    assert saved.getpixel((10, 10)) == (0, 0, 0)


def test_strokes_only_tesseract_tsv_overlay_preserves_vectors_and_extracts_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image, ImageDraw, ImageFont
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    # Build a 2-page vector PDF (zero embedded images)
    vec_pdf = tmp_path / "two_page_vec.pdf"
    cvs = canvas.Canvas(str(vec_pdf), pagesize=A4)
    cvs.line(50, 700, 500, 700)
    cvs.showPage()
    cvs.line(50, 650, 500, 650)
    cvs.showPage()
    cvs.save()

    # Build a clean strokes-only PNG for page 1
    strokes_png = tmp_path / "strokes_p0001.png"
    img = Image.new("RGB", (1200, 500), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 56)
    draw.text((80, 120), "CLEAN STROKES 2026", fill="black", font=font)
    img.save(strokes_png)

    def _forbid_ocrmypdf(*args, **kwargs):
        raise AssertionError("ocrmypdf.ocr should not be called when all pages are handled")

    monkeypatch.setattr(ocrmypdf, "ocr", _forbid_ocrmypdf)

    out_pdf = tmp_path / "final.pdf"
    out_txt = tmp_path / "final.txt"
    engine = OcrMyPdfEngine(languages=["eng"], pagesegmode=6, oversample=300)
    result = engine.process(
        vec_pdf,
        out_pdf,
        out_txt,
        embedded_pages={0: PageRecognition(page_index=0, text="RTR Page One")},
        strokes_only_images={1: strokes_png},
    )

    assert result.page_count == 2
    assert result.embedded_text_pages == 1
    assert result.ocr_fallback_pages == 1

    txt = out_txt.read_text(encoding="utf-8")
    assert "RTR Page One" in txt
    assert "CLEAN" in txt.upper()
    assert "2026" in txt
    assert txt.index("RTR Page One") < txt.upper().index("CLEAN")

    reader = PdfReader(str(out_pdf))
    assert len(reader.pages) == 2
    assert len(reader.pages[0].images) == 0
    assert len(reader.pages[1].images) == 0
    assert "RTR Page One" in (reader.pages[0].extract_text() or "")
    p1_text = (reader.pages[1].extract_text() or "").upper()
    assert "CLEAN" in p1_text
    assert "2026" in p1_text
    assert b"3 Tr" in reader.pages[1].get_contents().get_data()


def test_ollama_engine_hybrid_rtr_and_ollama_fallback_preserves_vectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.request

    from PIL import Image
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    from note_pipeline.ocr import OllamaVisionOcrEngine

    vec_pdf = tmp_path / "hybrid_vec.pdf"
    cvs = canvas.Canvas(str(vec_pdf), pagesize=A4)
    cvs.line(50, 700, 500, 700)
    cvs.showPage()
    cvs.line(50, 650, 500, 650)
    cvs.showPage()
    cvs.save()

    p1_png = tmp_path / "ocr_page_p0001.png"
    Image.new("RGB", (400, 300), "white").save(p1_png)

    captured_requests: list[tuple[str, dict]] = []

    class _FakeHttpResp:
        def __init__(self, body: dict) -> None:
            self._data = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *_: object) -> None:
            pass

    def _fake_urlopen(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        captured_requests.append((req.full_url, body))
        return _FakeHttpResp(
            {
                "response": (
                    "<think>Examining handwritten strokes...</think>\n"
                    "```text\nOllama Transcribed Page One\n- Bullet item\n```"
                )
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    engine = OllamaVisionOcrEngine(
        base_url="http://localhost:11434",
        model="qwen2.5vl:7b",
        timeout_seconds=60.0,
    )
    out_pdf = tmp_path / "out.pdf"
    out_txt = tmp_path / "out.txt"
    result = engine.process(
        vec_pdf,
        out_pdf,
        out_txt,
        embedded_pages={0: PageRecognition(page_index=0, text="MyScript RTR Page Zero")},
        ocr_page_images={1: p1_png},
    )

    assert len(captured_requests) == 1
    req_url, req_body = captured_requests[0]
    assert req_url == "http://localhost:11434/api/generate"
    assert req_body["model"] == "qwen2.5vl:7b"
    assert req_body["think"] is False
    assert req_body["stream"] is False
    assert req_body["options"] == {"temperature": 0}
    assert len(req_body["images"]) == 1

    assert result.page_count == 2
    assert result.embedded_text_pages == 1
    assert result.ocr_fallback_pages == 1

    txt = out_txt.read_text(encoding="utf-8")
    assert txt == "MyScript RTR Page Zero\n\nOllama Transcribed Page One\n- Bullet item\n"
    assert "```" not in txt
    assert "<think>" not in txt

    reader = PdfReader(str(out_pdf))
    assert len(reader.pages) == 2
    assert len(reader.pages[0].images) == 0
    assert len(reader.pages[1].images) == 0
    assert "MyScript RTR Page Zero" in (reader.pages[0].extract_text() or "")
    assert "Ollama Transcribed Page One" in (reader.pages[1].extract_text() or "")
    assert b"3 Tr" in reader.pages[1].get_contents().get_data()


def test_ollama_engine_skips_http_when_all_pages_embedded_and_fails_cleanly_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.error
    import urllib.request

    from PIL import Image
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    from note_pipeline.ocr import OllamaVisionOcrEngine, check_ollama_ready

    vec_pdf = tmp_path / "two_pages.pdf"
    cvs = canvas.Canvas(str(vec_pdf), pagesize=A4)
    cvs.line(50, 700, 400, 700)
    cvs.showPage()
    cvs.line(50, 650, 400, 650)
    cvs.showPage()
    cvs.save()

    # 1. All-embedded notebook must never call Ollama
    def _forbid_http(*args, **kwargs):
        raise AssertionError("Ollama HTTP must NOT be called when all pages have RTR text")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_http)
    engine = OllamaVisionOcrEngine(model="qwen2.5vl:7b")
    out_rtr_pdf = tmp_path / "rtr.pdf"
    out_rtr_txt = tmp_path / "rtr.txt"
    res = engine.process(
        vec_pdf,
        out_rtr_pdf,
        out_rtr_txt,
        embedded_pages={
            0: PageRecognition(page_index=0, text="RTR One"),
            1: PageRecognition(page_index=1, text="RTR Two"),
        },
    )
    assert res.embedded_text_pages == 2
    assert res.ocr_fallback_pages == 0
    assert out_rtr_txt.read_text(encoding="utf-8") == "RTR One\n\nRTR Two\n"

    # 2. Mid-document Ollama failure creates ZERO partial output files
    p0_png = tmp_path / "p0.png"
    p1_png = tmp_path / "p1.png"
    Image.new("RGB", (200, 200), "white").save(p0_png)
    Image.new("RGB", (200, 200), "white").save(p1_png)

    call_count = 0

    class _OkResp:
        def read(self) -> bytes:
            return json.dumps({"response": "Page 0 OK"}).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *_: object) -> None:
            pass

    def _fail_on_second(req, timeout=None):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return _OkResp()
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", _fail_on_second)
    fail_pdf = tmp_path / "fail_out.pdf"
    fail_txt = tmp_path / "fail_out.txt"
    with pytest.raises(RuntimeError, match="Ollama request failed"):
        engine.process(
            vec_pdf,
            fail_pdf,
            fail_txt,
            ocr_page_images={0: p0_png, 1: p1_png},
        )
    assert not fail_pdf.exists()
    assert not fail_txt.exists()

    # 3. check_ollama_ready reports ready vs missing model vs unreachable
    class _TagsResp:
        def read(self) -> bytes:
            return json.dumps({"models": [{"name": "qwen2.5vl:7b"}]}).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *_: object) -> None:
            pass

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _TagsResp())
    ok, _ = check_ollama_ready("http://localhost:11434", "qwen2.5vl:7b")
    assert ok is True
    ok_missing, msg_missing = check_ollama_ready("http://localhost:11434", "gemma3:12b")
    assert ok_missing is False
    assert "ollama pull gemma3:12b" in msg_missing


def test_ollama_engine_think_toggle_and_legacy_400_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import urllib.error
    import urllib.request

    from PIL import Image
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    from note_pipeline.ocr import OllamaVisionOcrEngine, _clean_llm_ocr_output

    # 1. _clean_llm_ocr_output strips closed and unclosed <think> blocks plus fences
    assert _clean_llm_ocr_output("<THINK>step 1</THINK>\nHello world") == "Hello world"
    assert _clean_llm_ocr_output("Keep this\n<think>truncated reasoning...") == "Keep this"
    assert _clean_llm_ocr_output("<think>only reasoning") == ""

    vec_pdf = tmp_path / "two_pages.pdf"
    cvs = canvas.Canvas(str(vec_pdf), pagesize=A4)
    cvs.line(50, 700, 400, 700)
    cvs.showPage()
    cvs.line(50, 650, 400, 650)
    cvs.showPage()
    cvs.save()

    p0_png = tmp_path / "p0.png"
    p1_png = tmp_path / "p1.png"
    Image.new("RGB", (200, 200), "white").save(p0_png)
    Image.new("RGB", (200, 200), "white").save(p1_png)

    class _OkResp:
        def __init__(self, text: str) -> None:
            self._data = json.dumps({"response": text}).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *_: object) -> None:
            pass

    def _http_400_no_think(url: str) -> urllib.error.HTTPError:
        err_payload = json.dumps(
            {"error": '"qwen2.5vl:7b" does not support thinking'}
        ).encode("utf-8")
        return urllib.error.HTTPError(
            url=url,
            code=400,
            msg="Bad Request",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(err_payload),
        )

    # 2. Legacy server rejects "think": false with HTTP 400 -> retries once without
    #    "think" and caches the fallback for subsequent pages.
    sent_payloads: list[dict[str, object]] = []
    page_counter = 0

    def _legacy_server(req, timeout=None):
        nonlocal page_counter
        body = json.loads(req.data.decode("utf-8"))
        sent_payloads.append(body)
        if "think" in body:
            raise _http_400_no_think(req.full_url)
        page_counter += 1
        return _OkResp(f"Legacy Page {page_counter}")

    monkeypatch.setattr(urllib.request, "urlopen", _legacy_server)
    legacy_engine = OllamaVisionOcrEngine(model="qwen2.5vl:7b", think=False)
    out_pdf = tmp_path / "legacy.pdf"
    out_txt = tmp_path / "legacy.txt"
    res = legacy_engine.process(
        vec_pdf,
        out_pdf,
        out_txt,
        ocr_page_images={0: p0_png, 1: p1_png},
    )
    assert res.ocr_fallback_pages == 2
    assert out_txt.read_text(encoding="utf-8") == "Legacy Page 1\n\nLegacy Page 2\n"
    # Page 0: attempted think=False (400), retried without think (200);
    # Page 1: omitted think immediately (200).
    assert len(sent_payloads) == 3
    assert sent_payloads[0]["think"] is False
    assert "think" not in sent_payloads[1]
    assert "think" not in sent_payloads[2]

    # 3. Explicit think=True sends "think": True and surfaces HTTP 400 if unsupported
    think_true_payloads: list[dict[str, object]] = []

    def _reject_think_true(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        think_true_payloads.append(body)
        raise _http_400_no_think(req.full_url)

    monkeypatch.setattr(urllib.request, "urlopen", _reject_think_true)
    think_engine = OllamaVisionOcrEngine(model="qwen2.5vl:7b", think=True)
    fail_pdf = tmp_path / "think_fail.pdf"
    fail_txt = tmp_path / "think_fail.txt"
    with pytest.raises(RuntimeError, match="does not support thinking"):
        think_engine.process(
            vec_pdf,
            fail_pdf,
            fail_txt,
            ocr_page_images={0: p0_png, 1: p1_png},
        )
    assert len(think_true_payloads) == 1
    assert think_true_payloads[0]["think"] is True
    assert not fail_pdf.exists()
    assert not fail_txt.exists()

    # 4. Pipeline wiring forwards config.ollama_think into OllamaVisionOcrEngine
    from note_pipeline.config import PipelineConfig
    from note_pipeline.pipeline import _build_default_ocr_engine

    default_engine = _build_default_ocr_engine(
        PipelineConfig(source_folder_id="s", destination_folder_id="d")
    )
    assert isinstance(default_engine, OllamaVisionOcrEngine)
    assert default_engine.think is False

    enabled_engine = _build_default_ocr_engine(
        PipelineConfig(source_folder_id="s", destination_folder_id="d", ollama_think=True)
    )
    assert isinstance(enabled_engine, OllamaVisionOcrEngine)
    assert enabled_engine.think is True
