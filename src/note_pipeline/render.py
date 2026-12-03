"""Supernote .note to temporary PDF renderer and RTR text extractor using supernotelib."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any, Protocol

import supernotelib as sn
from pypdf import PdfReader

from note_pipeline.models import PageRecognition, RecognizedWord, RenderResult

logger = logging.getLogger(__name__)

# Physical screen dimensions in millimeters (width, height) in portrait orientation,
# matching MyScript iink JIIX bounding-box coordinates emitted by Supernote firmware.
_DEVICE_MM_DIMENSIONS: dict[str, tuple[float, float]] = {
    "A5": (157.8, 210.4),
    "A5X": (157.8, 210.4),
    "A6": (118.9, 158.5),
    "A6X": (118.9, 158.5),
    "N6": (118.9, 158.5),  # Supernote Nomad (A6 X2)
    "N5": (162.6, 216.7),  # Supernote Manta (A5 X2)
}
_DEFAULT_MM_DIMENSIONS: tuple[float, float] = (157.8, 210.4)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _decode_recogn_json(raw: Any) -> dict[str, Any] | None:
    """Decode Supernote page.get_recogn_text() base64-encoded JIIX JSON payload."""
    if not raw or not isinstance(raw, (bytes, bytearray, str)):
        return None

    text: str | None = None
    try:
        decoded_bytes = base64.b64decode(raw, validate=False)
        candidate = decoded_bytes.decode("utf-8")
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    try:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        logger.debug("Unable to decode Supernote recognition JSON payload", exc_info=True)
    return None


def _extract_words_and_text_from_jiix(
    recogn: dict[str, Any],
) -> tuple[tuple[RecognizedWord, ...], str]:
    """Extract spatially sorted words (with bounding boxes) and fallback text from JIIX."""
    elements = recogn.get("elements")
    if not isinstance(elements, list):
        return (), ""

    text_elements: list[tuple[float, dict[str, Any]]] = []
    for elem in elements:
        if not isinstance(elem, dict) or elem.get("type") != "Text":
            continue
        label = elem.get("label", "")
        if not isinstance(label, str) or not label.strip():
            continue

        elem_y = 0.0
        words_raw = elem.get("words")
        found_y = False
        if isinstance(words_raw, list):
            for word in words_raw:
                if isinstance(word, dict):
                    bbox = word.get("bounding-box")
                    if isinstance(bbox, dict) and _is_number(bbox.get("y")):
                        elem_y = float(bbox["y"])
                        found_y = True
                        break
        if not found_y:
            bbox = elem.get("bounding-box")
            if isinstance(bbox, dict) and _is_number(bbox.get("y")):
                elem_y = float(bbox["y"])

        text_elements.append((elem_y, elem))

    if not text_elements:
        return (), ""

    text_elements.sort(key=lambda item: item[0])

    words: list[RecognizedWord] = []
    fallback_parts: list[str] = []
    prev_y: float | None = None

    for elem_y, elem in text_elements:
        label = elem.get("label", "").strip()
        if prev_y is not None:
            fallback_parts.append("\n" if (elem_y - prev_y) > 3 else " ")
        fallback_parts.append(label)
        prev_y = elem_y

        words_raw = elem.get("words")
        if not isinstance(words_raw, list):
            continue
        for word in words_raw:
            if not isinstance(word, dict):
                continue
            word_label = word.get("label", "")
            if not isinstance(word_label, str) or not word_label.strip():
                continue
            bbox = word.get("bounding-box")
            x = y = width = height = None
            if (
                isinstance(bbox, dict)
                and _is_number(bbox.get("x"))
                and _is_number(bbox.get("y"))
                and _is_number(bbox.get("width"))
                and _is_number(bbox.get("height"))
            ):
                x = float(bbox["x"])
                y = float(bbox["y"])
                width = float(bbox["width"])
                height = float(bbox["height"])
            words.append(
                RecognizedWord(
                    text=word_label.strip(),
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                )
            )

    return tuple(words), "".join(fallback_parts).strip()


def _infer_page_mm_dimensions(notebook: Any, page: Any) -> tuple[float, float]:
    """Infer portrait/landscape physical coordinate dimensions (mm) for a Supernote page."""
    equipment: str | None = None
    try:
        get_meta = getattr(notebook, "get_metadata", None)
        metadata = get_meta() if callable(get_meta) else getattr(notebook, "metadata", None)
        header = getattr(metadata, "header", None)
        if isinstance(header, dict):
            raw_eq = header.get("APPLY_EQUIPMENT")
            if isinstance(raw_eq, str):
                equipment = raw_eq.strip().upper()
    except Exception:
        equipment = None

    width_mm, height_mm = _DEVICE_MM_DIMENSIONS.get(equipment or "", _DEFAULT_MM_DIMENSIONS)

    horizontal_const = getattr(
        getattr(getattr(sn, "fileformat", None), "Page", None),
        "ORIENTATION_HORIZONTAL",
        "1090",
    )
    try:
        if (
            callable(getattr(page, "get_orientation", None))
            and page.get_orientation() == horizontal_const
        ):
            return height_mm, width_mm
    except Exception:
        pass
    return width_mm, height_mm


def _extract_embedded_pages(notebook: Any, total_pages: int) -> dict[int, PageRecognition]:
    """Inspect each page of a loaded Supernote notebook for completed RTR text."""
    is_rtr_fn = getattr(notebook, "is_realtime_recognition", None)
    if not callable(is_rtr_fn):
        return {}
    try:
        if is_rtr_fn() is not True:
            return {}
    except Exception:
        return {}

    recogn_done = getattr(
        getattr(getattr(sn, "fileformat", None), "Page", None),
        "RECOGNSTATUS_DONE",
        1,
    )

    text_converter = None
    text_converter_cls = getattr(getattr(sn, "converter", None), "TextConverter", None)
    if text_converter_cls is not None:
        try:
            text_converter = text_converter_cls(notebook)
        except Exception:
            logger.debug("Could not initialize supernotelib TextConverter", exc_info=True)

    embedded: dict[int, PageRecognition] = {}
    for page_index in range(total_pages):
        try:
            page = notebook.get_page(page_index)
            status = page.get_recogn_status()
        except (TypeError, ValueError, AttributeError, IndexError):
            continue

        if not isinstance(status, int) or isinstance(status, bool) or status != recogn_done:
            continue

        words: tuple[RecognizedWord, ...] = ()
        fallback_text = ""
        try:
            raw_recogn = page.get_recogn_text()
        except Exception:
            raw_recogn = None

        recogn_json = _decode_recogn_json(raw_recogn)
        if recogn_json is not None:
            words, fallback_text = _extract_words_and_text_from_jiix(recogn_json)

        converted_text: str | None = None
        if text_converter is not None:
            try:
                candidate = text_converter.convert(page_index)
                if isinstance(candidate, str) and candidate.strip():
                    converted_text = candidate.strip()
            except Exception:
                logger.debug(
                    "TextConverter failed on page %d; falling back to decoded JIIX text",
                    page_index,
                    exc_info=True,
                )

        page_text = converted_text or fallback_text
        if not page_text.strip():
            continue

        coord_w, coord_h = _infer_page_mm_dimensions(notebook, page)
        embedded[page_index] = PageRecognition(
            page_index=page_index,
            text=page_text.strip(),
            words=words,
            coord_width=coord_w,
            coord_height=coord_h,
        )

    return embedded


def _render_fallback_page_images(
    notebook: Any,
    page_indices: list[int],
    out_dir: Path,
    *,
    strip_background: bool = False,
) -> dict[int, Path]:
    """Render fallback-page PNGs via supernotelib ImageConverter (optionally hiding BGLAYER)."""
    if not page_indices:
        return {}

    img_converter_cls = getattr(getattr(sn, "converter", None), "ImageConverter", None)
    if img_converter_cls is None:
        return {}

    overlay = None
    if strip_background:
        visibility_enum = getattr(getattr(sn, "converter", None), "VisibilityOverlay", None)
        if visibility_enum is None:
            return {}
        overlay = {"BGLAYER": visibility_enum.INVISIBLE}

    try:
        from PIL import Image

        img_converter = img_converter_cls(notebook)
    except Exception:
        logger.debug("Could not initialize supernotelib ImageConverter", exc_info=True)
        return {}

    rendered: dict[int, Path] = {}
    prefix = "strokes" if strip_background else "ocr_page"
    for page_idx in page_indices:
        try:
            if overlay is not None:
                img = img_converter.convert(page_idx, visibility_overlay=overlay)
            else:
                img = img_converter.convert(page_idx)
            if img is None:
                continue
            if "A" in img.getbands():
                bg = Image.new("RGB", img.size, "white")
                bg.paste(img, mask=img.getchannel("A"))
                final_img = bg
            else:
                final_img = img.convert("RGB")
            out_path = out_dir / f"{prefix}_p{page_idx:04d}.png"
            final_img.save(str(out_path), format="PNG")
            rendered[page_idx] = out_path
        except Exception:
            logger.debug(
                "Could not render fallback image for page %d",
                page_idx,
                exc_info=True,
            )
    return rendered


class NoteRenderer(Protocol):
    """Protocol for converting a .note file into a temporary PDF."""

    def render_to_pdf(self, note_path: Path, temp_pdf_path: Path) -> RenderResult: ...


class SupernoteRenderer:
    """Renders Supernote .note files to temporary PDFs locally via supernotelib."""

    def __init__(
        self,
        *,
        vectorize: bool = True,
        enable_links: bool = False,
        use_embedded_recognition: bool = True,
        strip_background_for_ocr: bool = False,
        render_fallback_images: bool = False,
    ) -> None:
        self.vectorize = vectorize
        self.enable_links = enable_links
        self.use_embedded_recognition = use_embedded_recognition
        self.strip_background_for_ocr = strip_background_for_ocr
        self.render_fallback_images = render_fallback_images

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

        effective_pages = min(total_pages, page_count)
        embedded_pages: dict[int, PageRecognition] = {}
        if self.use_embedded_recognition:
            embedded_pages = _extract_embedded_pages(notebook, effective_pages)

        strokes_only_images: dict[int, Path] = {}
        ocr_page_images: dict[int, Path] = {}
        if self.strip_background_for_ocr or self.render_fallback_images:
            fallback_indices = [idx for idx in range(effective_pages) if idx not in embedded_pages]
            fallback_images = _render_fallback_page_images(
                notebook,
                fallback_indices,
                temp_pdf_path.parent,
                strip_background=self.strip_background_for_ocr,
            )
            ocr_page_images = fallback_images
            if self.strip_background_for_ocr:
                strokes_only_images = fallback_images

        return RenderResult(
            temp_pdf_path=temp_pdf_path,
            page_count=page_count,
            embedded_pages=embedded_pages,
            strokes_only_images=strokes_only_images,
            ocr_page_images=ocr_page_images,
        )
