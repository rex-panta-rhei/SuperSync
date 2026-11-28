"""End-to-end tests running real offline OCRmyPDF + Tesseract through NoteSyncPipeline."""

from __future__ import annotations

import io
from pathlib import Path

from pypdf import PdfReader

from note_pipeline.config import PipelineConfig
from note_pipeline.ocr import OcrMyPdfEngine
from note_pipeline.pipeline import NoteSyncPipeline, verify_destination_state
from note_pipeline.state import StateStore
from tests.conftest import FakeDriveBackend, RasterTestRenderer


def test_e2e_recursive_sync_real_offline_ocr_idempotency_and_cleanup(
    fake_drive: FakeDriveBackend,
    tmp_path: Path,
    fixed_clock,
) -> None:
    temp_root = tmp_path / "ephemeral_work"
    cfg = PipelineConfig(
        source_folder_id="src_root",
        destination_folder_id="dst_root",
        state_db_path=tmp_path / "state.db",
        temp_root=temp_root,
        max_workers=2,
        ocr_languages=["eng"],
    )

    # Seed destination-only file that must remain untouched
    dest_only = fake_drive.seed_file("dst_root", "KeepMe.pdf", b"DEST_ONLY")

    # Seed nested .note files + one corrupt .note to verify per-file fault isolation
    sub = fake_drive.create_folder("src_root", "ClientA")
    fake_drive.seed_file("src_root", "Daily.note", b"PROJECT APOLLO\nSTATUS GREEN")
    fake_drive.seed_file(sub.file_id, "Spec.note", b"ARCHITECTURE DESIGN 2026")
    corrupt = fake_drive.seed_file(sub.file_id, "Broken.note", b"CORRUPT_PAYLOAD")

    with StateStore(cfg.state_db_path) as state:
        pipeline = NoteSyncPipeline(
            config=cfg,
            drive=fake_drive,
            state=state,
            renderer=RasterTestRenderer(),
            ocr_engine=OcrMyPdfEngine(languages=["eng"], force_ocr=True, deskew=False, jobs=1),
            clock=fixed_clock,
        )

        # 1. Dry-run plans all 3 files without mutating Drive or creating temp files
        dry = pipeline.run(dry_run=True)
        assert dry.scanned == 3
        assert dry.processed == 3
        assert fake_drive.download_calls == []
        assert fake_drive.upload_calls == []

        # 2. Real sync: 2 succeed via real Tesseract OCR, 1 fails cleanly in isolation
        s1 = pipeline.run()
        assert s1.scanned == 3
        assert s1.processed == 2
        assert s1.failed == 1

        # Verify temp directory has ZERO leaked temporary PDFs or .note downloads
        assert temp_root.exists()
        assert list(temp_root.iterdir()) == []

        # Verify destination-only file survived untouched
        assert fake_drive.contents[dest_only.file_id] == b"DEST_ONLY"

        # Verify searchable PDF and plain text in destination Drive
        dst_root_map = fake_drive.children_map("dst_root")
        assert {"KeepMe.pdf", "Daily.pdf", "Daily.txt", "ClientA"} == set(dst_root_map.keys())
        daily_txt = fake_drive.contents[dst_root_map["Daily.txt"].file_id].decode("utf-8").upper()
        assert "APOLLO" in daily_txt

        daily_pdf_bytes = fake_drive.contents[dst_root_map["Daily.pdf"].file_id]
        reader = PdfReader(io.BytesIO(daily_pdf_bytes))
        assert len(reader.pages) == 1
        assert "APOLLO" in (reader.pages[0].extract_text() or "").upper()

        client_map = fake_drive.children_map(dst_root_map["ClientA"].file_id)
        assert set(client_map.keys()) == {"Spec.pdf", "Spec.txt"}
        spec_txt = fake_drive.contents[client_map["Spec.txt"].file_id].decode("utf-8").upper()
        assert "2026" in spec_txt

        # 3. Fix corrupt file and re-run -> 2 skipped (idempotent), 1 recovered!
        fake_drive.reset_counters()
        fake_drive.modify_file_bytes(corrupt.file_id, b"RECOVERED NOTE 999")
        s2 = pipeline.run()
        assert s2.skipped == 2
        assert s2.recreated == 1
        assert s2.failed == 0
        assert len(fake_drive.download_calls) == 1  # Only the fixed file was downloaded

        # 4. Third run with no changes -> strictly zero downloads or uploads
        fake_drive.reset_counters()
        s3 = pipeline.run()
        assert s3.skipped == 3
        assert s3.processed == 0
        assert s3.recreated == 0
        assert fake_drive.download_calls == []
        assert fake_drive.upload_calls == []

        # 5. Verify audit passes with 6 tracked outputs (3 PDFs + 3 TXTs)
        audit = verify_destination_state(fake_drive, state)
        assert len(audit["ok"]) == 6
        assert audit["missing_in_drive"] == []
        assert audit["name_drift"] == []


def test_e2e_hybrid_rtr_and_cache_invalidation_on_toggle(
    fake_drive: FakeDriveBackend,
    tmp_path: Path,
    fixed_clock,
) -> None:
    from pypdf import PdfWriter

    from note_pipeline.models import PageRecognition, RecognizedWord, RenderResult
    from tests.conftest import make_image_only_pdf

    class HybridTestRenderer:
        """Two-page renderer: page 0 has embedded RTR text, page 1 requires Tesseract fallback."""

        def render_to_pdf(self, note_path: Path, temp_pdf_path: Path) -> RenderResult:
            p0 = temp_pdf_path.parent / "p0.pdf"
            p1 = temp_pdf_path.parent / "p1.pdf"
            make_image_only_pdf(["RASTER ONLY PAGE ONE"], p0)
            make_image_only_pdf(["TESSERACT PAGE TWO 2026"], p1)
            writer = PdfWriter()
            writer.append(str(p0))
            writer.append(str(p1))
            with temp_pdf_path.open("wb") as fh:
                writer.write(fh)
            p0.unlink()
            p1.unlink()
            return RenderResult(
                temp_pdf_path=temp_pdf_path,
                page_count=2,
                embedded_pages={
                    0: PageRecognition(
                        page_index=0,
                        text="MyScript Embedded Page One",
                        words=(
                            RecognizedWord("MyScript", 10.0, 20.0, 30.0, 8.0),
                            RecognizedWord("Embedded", 42.0, 20.0, 32.0, 8.0),
                            RecognizedWord("Page", 76.0, 20.0, 18.0, 8.0),
                            RecognizedWord("One", 96.0, 20.0, 14.0, 8.0),
                        ),
                        coord_width=157.8,
                        coord_height=210.4,
                    )
                },
            )

    temp_root = tmp_path / "hybrid_work"
    fake_drive.seed_file("src_root", "Hybrid.note", b"HYBRID_NOTE_BYTES")

    cfg_hybrid = PipelineConfig(
        source_folder_id="src_root",
        destination_folder_id="dst_root",
        state_db_path=tmp_path / "state.db",
        temp_root=temp_root,
        max_workers=1,
        use_embedded_recognition=True,
    )

    with StateStore(cfg_hybrid.state_db_path) as state:
        p_hybrid = NoteSyncPipeline(
            config=cfg_hybrid,
            drive=fake_drive,
            state=state,
            renderer=HybridTestRenderer(),
            ocr_engine=OcrMyPdfEngine(languages=["eng"], force_ocr=True, deskew=False, jobs=1),
            clock=fixed_clock,
        )

        # 1. Sync with hybrid mode enabled -> page 0 uses embedded text, page 1 uses Tesseract
        s1 = p_hybrid.run()
        assert s1.processed == 1
        assert s1.failed == 0
        assert "1 embedded + 1 ocr" in s1.outcomes[0].detail
        assert list(temp_root.iterdir()) == []

        dst_map = fake_drive.children_map("dst_root")
        txt_hybrid = fake_drive.contents[dst_map["Hybrid.txt"].file_id].decode("utf-8")
        assert "MyScript Embedded Page One" in txt_hybrid
        assert "TESSERACT" in txt_hybrid.upper()
        assert "2026" in txt_hybrid

        pdf_hybrid = PdfReader(io.BytesIO(fake_drive.contents[dst_map["Hybrid.pdf"].file_id]))
        assert len(pdf_hybrid.pages) == 2
        assert "MyScript" in (pdf_hybrid.pages[0].extract_text() or "")
        assert "TESSERACT" in (pdf_hybrid.pages[1].extract_text() or "").upper()

        # 2. Re-run with same config -> skipped
        fake_drive.reset_counters()
        s2 = p_hybrid.run()
        assert s2.skipped == 1
        assert fake_drive.download_calls == []

        # 3. Disable hybrid mode -> signature changes -> automatic re-processing with pure OCR!
        cfg_ocr_only = cfg_hybrid.model_copy(update={"use_embedded_recognition": False})
        p_ocr_only = NoteSyncPipeline(
            config=cfg_ocr_only,
            drive=fake_drive,
            state=state,
            renderer=HybridTestRenderer(),
            ocr_engine=OcrMyPdfEngine(languages=["eng"], force_ocr=True, deskew=False, jobs=1),
            clock=fixed_clock,
        )
        fake_drive.reset_counters()
        s3 = p_ocr_only.run()
        assert s3.recreated == 1
        assert s3.failed == 0
        assert len(fake_drive.download_calls) == 1

        txt_ocr_only = fake_drive.contents[dst_map["Hybrid.txt"].file_id].decode("utf-8").upper()
        assert "RASTER ONLY PAGE ONE" in txt_ocr_only
        assert "MYSCRIPT" not in txt_ocr_only
