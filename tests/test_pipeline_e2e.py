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
