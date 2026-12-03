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

        # Verify searchable PDF and plain text in destination Drive (+ .state.db snapshot)
        dst_root_map = fake_drive.children_map("dst_root")
        assert {"KeepMe.pdf", "Daily.pdf", "Daily.txt", "ClientA", ".state.db"} == set(
            dst_root_map.keys()
        )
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

        # 4. Third run with no changes -> strictly zero downloads, uploads, or .state.db updates
        fake_drive.reset_counters()
        s3 = pipeline.run()
        assert s3.skipped == 3
        assert s3.processed == 0
        assert s3.recreated == 0
        assert fake_drive.download_calls == []
        assert fake_drive.upload_calls == []
        assert fake_drive.update_content_calls == []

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


def test_e2e_multi_host_partitioned_state_bootstrap_and_opt_out(
    fake_drive: FakeDriveBackend,
    tmp_path: Path,
    fixed_clock,
) -> None:
    from note_pipeline.state import open_state_store
    from tests.test_dest_preservation import FastStubOcr, FastStubRenderer

    note = fake_drive.seed_file("src_root", "Roadmap.note", b"Q4 ROADMAP")

    # 1. Host A syncs into dst_root -> writes local partitioned state + uploads dst_root/.state.db
    cfg_a = PipelineConfig(
        source_folder_id="src_root",
        destination_folder_id="dst_root",
        state_db_path=tmp_path / "host_a" / "state.db",
        temp_root=tmp_path / "host_a_tmp",
        max_workers=1,
    )
    ocr_a = FastStubOcr()
    with open_state_store(cfg_a, fake_drive) as state_a:
        assert state_a.db_path == tmp_path / "host_a" / "dst_root" / "state.db"
        p_a = NoteSyncPipeline(
            config=cfg_a,
            drive=fake_drive,
            state=state_a,
            renderer=FastStubRenderer(),
            ocr_engine=ocr_a,
            clock=fixed_clock,
        )
        s1 = p_a.run()
        assert s1.processed == 1
        assert ocr_a.calls == 1
        assert ".state.db" in fake_drive.children_map("dst_root")
        state_file_id = fake_drive.children_map("dst_root")[".state.db"].file_id

        # No-op run on Host A must NOT upload or update .state.db
        fake_drive.reset_counters()
        s2 = p_a.run()
        assert s2.skipped == 1
        assert fake_drive.upload_calls == []
        assert fake_drive.update_content_calls == []

    # 2. Fresh Host B has no local state -> bootstraps from dst_root/.state.db -> ZERO re-OCR!
    cfg_b = PipelineConfig(
        source_folder_id="src_root",
        destination_folder_id="dst_root",
        state_db_path=tmp_path / "host_b" / "state.db",
        temp_root=tmp_path / "host_b_tmp",
        max_workers=1,
    )
    assert not cfg_b.resolved_state_db_path().exists()
    ocr_b = FastStubOcr()
    fake_drive.reset_counters()
    with open_state_store(cfg_b, fake_drive) as state_b:
        assert state_b.db_path == tmp_path / "host_b" / "dst_root" / "state.db"
        assert state_file_id in fake_drive.download_calls

        fake_drive.reset_counters()
        p_b = NoteSyncPipeline(
            config=cfg_b,
            drive=fake_drive,
            state=state_b,
            renderer=FastStubRenderer(),
            ocr_engine=ocr_b,
            clock=fixed_clock,
        )
        s_b1 = p_b.run()
        assert s_b1.skipped == 1
        assert ocr_b.calls == 0
        assert fake_drive.upload_calls == []
        assert fake_drive.update_content_calls == []

        # Host B processes a modified note -> updates .state.db in place (same file_id)
        fake_drive.modify_file_bytes(note.file_id, b"Q4 ROADMAP REV2")
        s_b2 = p_b.run()
        assert s_b2.recreated == 1
        assert ocr_b.calls == 1
        assert fake_drive.children_map("dst_root")[".state.db"].file_id == state_file_id
        assert state_file_id in fake_drive.update_content_calls

    # 3. Separate destination with sync_state_to_dest=False keeps local partition, never uploads
    fake_drive.add_root_folder("dst_local_only", "LocalOnly")
    cfg_opt_out = PipelineConfig(
        source_folder_id="src_root",
        destination_folder_id="dst_local_only",
        state_db_path=tmp_path / "host_a" / "state.db",
        sync_state_to_dest=False,
        max_workers=1,
    )
    with open_state_store(cfg_opt_out, fake_drive) as state_local:
        assert state_local.db_path == tmp_path / "host_a" / "dst_local_only" / "state.db"
        p_local = NoteSyncPipeline(
            config=cfg_opt_out,
            drive=fake_drive,
            state=state_local,
            renderer=FastStubRenderer(),
            ocr_engine=FastStubOcr(),
            clock=fixed_clock,
        )
        s_local = p_local.run()
        assert s_local.processed == 1
        assert ".state.db" not in fake_drive.children_map("dst_local_only")


def test_progress_callback_and_terminal_tracker_across_stages(
    fake_drive: FakeDriveBackend,
    tmp_path: Path,
    fixed_clock,
    caplog,
) -> None:
    import logging

    from rich.console import Console

    from note_pipeline.cli import _TerminalProgressTracker
    from note_pipeline.models import SyncProgressEvent
    from note_pipeline.state import open_state_store
    from tests.test_dest_preservation import FastStubOcr, FastStubRenderer

    fake_drive.seed_file("src_root", "[2026] Alpha.note", b"ALPHA")
    fake_drive.seed_file("src_root", "Beta.note", b"BETA")
    fake_drive.seed_file("src_root", "Gamma.note", b"GAMMA")

    cfg = PipelineConfig(
        source_folder_id="src_root",
        destination_folder_id="dst_root",
        state_db_path=tmp_path / "state.db",
        max_workers=2,
    )

    with open_state_store(cfg, fake_drive) as state:
        pipeline = NoteSyncPipeline(
            config=cfg,
            drive=fake_drive,
            state=state,
            renderer=FastStubRenderer(),
            ocr_engine=FastStubOcr(),
            clock=fixed_clock,
        )

        # 1. Dry-run emits scanning -> planned -> done
        dry_events: list[SyncProgressEvent] = []
        pipeline.run(dry_run=True, on_progress=dry_events.append)
        assert [e.stage for e in dry_events] == ["scanning", "planned", "done"]

        # 2. Multi-worker sync feeds both event list and interactive Rich tracker cleanly
        events: list[SyncProgressEvent] = []
        tty_console = Console(file=io.StringIO(), force_terminal=True, width=120)
        with _TerminalProgressTracker(tty_console) as tracker:

            def _both(ev: SyncProgressEvent) -> None:
                events.append(ev)
                tracker.handle(ev)

            summary = pipeline.run(on_progress=_both)

        assert summary.processed == 3
        stages = [e.stage for e in events]
        assert stages[0] == "scanning"
        assert stages[1] == "planned"
        assert stages[-2] == "state_sync"
        assert stages[-1] == "done"

        planned = events[1]
        assert planned.total == 3
        assert planned.completed == 0

        starts = [e for e in events if e.stage == "file_start"]
        dones = [e for e in events if e.stage == "file_done"]
        assert len(starts) == 3
        assert len(dones) == 3
        assert [e.completed for e in dones] == [1, 2, 3]
        assert {e.path for e in dones} == {"[2026] Alpha.note", "Beta.note", "Gamma.note"}

        # 3. Non-TTY tracker logs concise [completed/total] progress lines without ANSI bar
        non_tty_console = Console(file=io.StringIO(), force_terminal=False)
        with caplog.at_level(logging.INFO, logger="note_pipeline.cli"):
            with _TerminalProgressTracker(non_tty_console) as log_tracker:
                for ev in events:
                    log_tracker.handle(ev)
        assert any("[3/3]" in rec.message for rec in caplog.records)


def test_e2e_ollama_failure_cleans_up_continues_queue_and_retries_next_run(
    fake_drive: FakeDriveBackend,
    tmp_path: Path,
    fixed_clock,
    monkeypatch,
) -> None:
    import json
    import urllib.error
    import urllib.request

    from PIL import Image
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    from note_pipeline.models import DriveFileStatus, PageRecognition, RenderResult
    from note_pipeline.state import open_state_store

    class MixedRtrAndStandardRenderer:
        """Renders RTR notes with embedded text and Standard notes with fallback PNGs."""

        def render_to_pdf(self, note_path: Path, temp_pdf_path: Path) -> RenderResult:
            payload = note_path.read_text(encoding="utf-8")
            cvs = canvas.Canvas(str(temp_pdf_path), pagesize=A4)
            cvs.line(40, 700, 400, 700)
            cvs.showPage()
            cvs.save()

            if payload.startswith("RTR:"):
                return RenderResult(
                    temp_pdf_path=temp_pdf_path,
                    page_count=1,
                    embedded_pages={
                        0: PageRecognition(page_index=0, text=payload.removeprefix("RTR:"))
                    },
                )

            png_path = temp_pdf_path.parent / "ocr_page_p0000.png"
            Image.new("RGB", (300, 200), "white").save(png_path)
            return RenderResult(
                temp_pdf_path=temp_pdf_path,
                page_count=1,
                ocr_page_images={0: png_path},
            )

    # Seed 3 files: RTR before, Standard (needs Ollama) in middle, RTR after
    fake_drive.seed_file("src_root", "01_FirstRtr.note", b"RTR:First RTR content")
    std_item = fake_drive.seed_file("src_root", "02_Standard.note", b"STD:Needs Ollama")
    fake_drive.seed_file("src_root", "03_LastRtr.note", b"RTR:Last RTR content")

    temp_root = tmp_path / "ollama_ephemeral"
    cfg = PipelineConfig(
        source_folder_id="src_root",
        destination_folder_id="dst_root",
        state_db_path=tmp_path / "state.db",
        temp_root=temp_root,
        max_workers=1,
        # Default ocr_backend="ollama" and use_embedded_recognition=True
    )
    assert cfg.ocr_backend == "ollama"

    # Run 1: Ollama is down -> 02_Standard fails cleanly, temp dir cleaned, 01 & 03 still succeed!
    def _ollama_down(req, timeout=None):
        raise urllib.error.URLError("Ollama service stopped")

    monkeypatch.setattr(urllib.request, "urlopen", _ollama_down)

    with open_state_store(cfg, fake_drive) as state:
        pipeline = NoteSyncPipeline(
            config=cfg,
            drive=fake_drive,
            state=state,
            renderer=MixedRtrAndStandardRenderer(),
            clock=fixed_clock,
        )
        s1 = pipeline.run()
        assert s1.scanned == 3
        assert s1.processed == 2
        assert s1.failed == 1
        assert list(temp_root.iterdir()) == []

        dst_map = fake_drive.children_map("dst_root")
        assert set(dst_map.keys()) == {
            "01_FirstRtr.pdf",
            "01_FirstRtr.txt",
            "03_LastRtr.pdf",
            "03_LastRtr.txt",
            ".state.db",
        }
        # Failed file recorded as FAILED in SQLite so next sync automatically retries it
        failed_rec = state.get_drive_file(std_item.file_id)
        assert failed_rec is not None
        assert failed_rec.status == DriveFileStatus.FAILED.value
        assert failed_rec.last_error is not None

        # Run 2: Ollama comes back online -> 01 & 03 skipped, 02_Standard retried and succeeds!
        class _OllamaOkResp:
            def read(self) -> bytes:
                return json.dumps({"response": "Recovered Ollama Handwriting"}).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *_: object) -> None:
                pass

        monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _OllamaOkResp())
        fake_drive.reset_counters()
        s2 = pipeline.run()
        assert s2.skipped == 2
        assert s2.recreated == 1
        assert s2.failed == 0
        assert len(fake_drive.download_calls) == 1
        assert list(temp_root.iterdir()) == []

        dst_map2 = fake_drive.children_map("dst_root")
        assert "02_Standard.pdf" in dst_map2
        assert "02_Standard.txt" in dst_map2
        assert (
            fake_drive.contents[dst_map2["02_Standard.txt"].file_id].decode("utf-8")
            == "Recovered Ollama Handwriting\n"
        )
        recovered_pdf_bytes = fake_drive.contents[dst_map2["02_Standard.pdf"].file_id]
        recovered_pdf = PdfReader(io.BytesIO(recovered_pdf_bytes))
        assert "Recovered Ollama Handwriting" in (recovered_pdf.pages[0].extract_text() or "")
        assert len(recovered_pdf.pages[0].images) == 0
