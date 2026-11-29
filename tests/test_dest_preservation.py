"""Preservation and collision tests for destination-only files, deletions, and date-postfixing."""

from __future__ import annotations

from pathlib import Path

from note_pipeline.config import PipelineConfig
from note_pipeline.models import DriveFileStatus, OcrResult, RenderResult
from note_pipeline.pipeline import NoteSyncPipeline
from note_pipeline.state import StateStore
from tests.conftest import FakeDriveBackend


class FastStubRenderer:
    """Fast deterministic renderer for preservation & Drive metadata tests."""

    def render_to_pdf(self, note_path: Path, temp_pdf_path: Path) -> RenderResult:
        temp_pdf_path.write_bytes(b"%PDF-1.4\n" + note_path.read_bytes())
        return RenderResult(temp_pdf_path=temp_pdf_path, page_count=1)


class FastStubOcr:
    """Fast deterministic OCR engine echoing source bytes into searchable PDF & TXT."""

    def __init__(self) -> None:
        self.calls: int = 0

    def process(
        self, temp_pdf_path: Path, output_pdf_path: Path, output_txt_path: Path
    ) -> OcrResult:
        self.calls += 1
        payload = temp_pdf_path.read_bytes().removeprefix(b"%PDF-1.4\n")
        text = payload.decode("utf-8", errors="replace").strip() + "\n"
        output_pdf_path.write_bytes(b"%PDF-SEARCHABLE\n" + payload)
        output_txt_path.write_text(text, encoding="utf-8")
        return OcrResult(
            pdf_path=output_pdf_path,
            txt_path=output_txt_path,
            page_count=1,
            extracted_chars=len(text.strip()),
        )


def test_destination_only_files_preserved_across_full_lifecycle(
    fake_drive: FakeDriveBackend,
    base_config: PipelineConfig,
    fixed_clock,
) -> None:
    # Seed destination-only files & folders BEFORE any sync runs
    dest_work = fake_drive.create_folder("dst_root", "Work")
    dest_only_root = fake_drive.seed_file(
        "dst_root", "HandPlaced.pdf", b"MY_MANUAL_PDF", mime_type="application/pdf"
    )
    dest_only_nested = fake_drive.seed_file(
        dest_work.file_id, "PersonalNotes.md", b"# Do not touch", mime_type="text/markdown"
    )
    dest_only_dir = fake_drive.create_folder("dst_root", "ArchiveOnly")
    dest_only_deep = fake_drive.seed_file(dest_only_dir.file_id, "Keep.txt", b"forever")

    # Seed source .note files
    src_work = fake_drive.create_folder("src_root", "Work")
    src_note = fake_drive.seed_file(src_work.file_id, "Standup.note", b"Standup version 1")

    ocr = FastStubOcr()
    with StateStore(base_config.state_db_path) as state:
        pipeline = NoteSyncPipeline(
            config=base_config,
            drive=fake_drive,
            state=state,
            renderer=FastStubRenderer(),
            ocr_engine=ocr,
            clock=fixed_clock,
        )

        # 1. Initial sync reuses existing dest Work folder and keeps destination-only files intact
        s1 = pipeline.run()
        assert s1.processed == 1
        assert s1.failed == 0
        work_children = fake_drive.children_map(dest_work.file_id)
        assert {"PersonalNotes.md", "Standup.pdf", "Standup.txt"} == set(work_children.keys())

        # 2. Delete source .note -> destination .pdf & .txt MUST remain untouched
        fake_drive.delete_source_file(src_note.file_id)
        s2 = pipeline.run()
        assert s2.orphaned == 1
        assert fake_drive.trash_calls == []
        assert set(fake_drive.children_map(dest_work.file_id).keys()) == {
            "PersonalNotes.md",
            "Standup.pdf",
            "Standup.txt",
        }

        # Verify every destination-only file is completely untouched
        assert fake_drive.contents[dest_only_root.file_id] == b"MY_MANUAL_PDF"
        assert fake_drive.contents[dest_only_nested.file_id] == b"# Do not touch"
        assert fake_drive.contents[dest_only_deep.file_id] == b"forever"
        assert not fake_drive.get_item(dest_only_root.file_id).trashed
        assert not fake_drive.get_item(dest_only_nested.file_id).trashed
        assert not fake_drive.get_item(dest_only_deep.file_id).trashed


def test_source_modification_recreates_destination_files(
    fake_drive: FakeDriveBackend,
    base_config: PipelineConfig,
    fixed_clock,
) -> None:
    src_note = fake_drive.seed_file("src_root", "Journal.note", b"Entry v1")
    ocr = FastStubOcr()

    with StateStore(base_config.state_db_path) as state:
        pipeline = NoteSyncPipeline(
            config=base_config,
            drive=fake_drive,
            state=state,
            renderer=FastStubRenderer(),
            ocr_engine=ocr,
            clock=fixed_clock,
        )
        s1 = pipeline.run()
        assert s1.processed == 1
        orig_children = fake_drive.children_map("dst_root")
        pdf_id = orig_children["Journal.pdf"].file_id
        txt_id = orig_children["Journal.txt"].file_id
        assert fake_drive.contents[txt_id] == b"Entry v1\n"

        # Modify source file content
        fake_drive.modify_file_bytes(src_note.file_id, b"Entry v2 updated")
        s2 = pipeline.run()
        assert s2.recreated == 1
        assert s2.processed == 0

        # Updated in place with new searchable PDF and TXT content
        assert fake_drive.contents[pdf_id] == b"%PDF-SEARCHABLE\nEntry v2 updated"
        assert fake_drive.contents[txt_id] == b"Entry v2 updated\n"
        assert set(fake_drive.children_map("dst_root").keys()) == {
            "Journal.pdf",
            "Journal.txt",
            ".state.db",
        }


def test_delete_then_recreate_collision_postfixes_existing_with_date_and_handles_same_day_repeats(
    fake_drive: FakeDriveBackend,
    base_config: PipelineConfig,
    fixed_clock,
) -> None:
    ocr = FastStubOcr()
    with StateStore(base_config.state_db_path) as state:
        pipeline = NoteSyncPipeline(
            config=base_config,
            drive=fake_drive,
            state=state,
            renderer=FastStubRenderer(),
            ocr_engine=ocr,
            clock=fixed_clock,
        )

        # Generation 1: sync Meeting.note ("ALPHA")
        g1 = fake_drive.seed_file("src_root", "Meeting.note", b"ALPHA", file_id="src_gen1")
        s1 = pipeline.run()
        assert s1.processed == 1
        assert (
            fake_drive.contents[fake_drive.children_map("dst_root")["Meeting.txt"].file_id]
            == b"ALPHA\n"
        )

        # Delete Generation 1 from source -> destination files remain intact
        fake_drive.delete_source_file(g1.file_id)
        s2 = pipeline.run()
        assert s2.orphaned == 1
        assert set(fake_drive.children_map("dst_root").keys()) == {
            "Meeting.pdf",
            "Meeting.txt",
            ".state.db",
        }

        # Generation 2: recreate Meeting.note ("BETA") -> Generation 1 renamed to _2026-11-27
        g2 = fake_drive.seed_file("src_root", "Meeting.note", b"BETA", file_id="src_gen2")
        s3 = pipeline.run()
        assert s3.processed == 1
        assert s3.archived_collisions == 2

        children_after_g2 = fake_drive.children_map("dst_root")
        assert set(children_after_g2.keys()) == {
            "Meeting_2026-11-27.pdf",
            "Meeting_2026-11-27.txt",
            "Meeting.pdf",
            "Meeting.txt",
            ".state.db",
        }
        assert (
            fake_drive.contents[children_after_g2["Meeting_2026-11-27.txt"].file_id] == b"ALPHA\n"
        )
        assert fake_drive.contents[children_after_g2["Meeting.txt"].file_id] == b"BETA\n"
        assert state.get_drive_file("src_gen1").status == DriveFileStatus.ARCHIVED.value
        assert state.get_drive_file("src_gen2").status == DriveFileStatus.ACTIVE.value

        # Generation 3 on the SAME day: delete g2, recreate Meeting.note ("GAMMA")
        fake_drive.delete_source_file(g2.file_id)
        pipeline.run()
        fake_drive.seed_file("src_root", "Meeting.note", b"GAMMA", file_id="src_gen3")
        s5 = pipeline.run()
        assert s5.processed == 1
        assert s5.archived_collisions == 2

        children_after_g3 = fake_drive.children_map("dst_root")
        assert set(children_after_g3.keys()) == {
            "Meeting_2026-11-27.pdf",
            "Meeting_2026-11-27.txt",
            "Meeting_2026-11-27_2.pdf",
            "Meeting_2026-11-27_2.txt",
            "Meeting.pdf",
            "Meeting.txt",
            ".state.db",
        }
        assert (
            fake_drive.contents[children_after_g3["Meeting_2026-11-27.txt"].file_id] == b"ALPHA\n"
        )
        assert (
            fake_drive.contents[children_after_g3["Meeting_2026-11-27_2.txt"].file_id] == b"BETA\n"
        )
        assert fake_drive.contents[children_after_g3["Meeting.txt"].file_id] == b"GAMMA\n"
        assert fake_drive.trash_calls == []


def test_unmanaged_destination_only_collision_skip_policy(
    fake_drive: FakeDriveBackend,
    base_config: PipelineConfig,
    fixed_clock,
) -> None:
    manual = fake_drive.seed_file(
        "dst_root", "Report.pdf", b"MANUAL_PDF_DO_NOT_OVERWRITE", mime_type="application/pdf"
    )
    fake_drive.seed_file("src_root", "Report.note", b"Supernote report")

    with StateStore(base_config.state_db_path) as state:
        pipeline = NoteSyncPipeline(
            config=base_config,
            drive=fake_drive,
            state=state,
            renderer=FastStubRenderer(),
            ocr_engine=FastStubOcr(),
            clock=fixed_clock,
        )
        summary = pipeline.run()
        assert summary.conflicts == 1
        assert summary.processed == 0
        # Unmanaged file must remain completely untouched
        assert fake_drive.contents[manual.file_id] == b"MANUAL_PDF_DO_NOT_OVERWRITE"
        assert set(fake_drive.children_map("dst_root").keys()) == {"Report.pdf", ".state.db"}


def test_source_move_relocates_outputs_without_reocr(
    fake_drive: FakeDriveBackend,
    base_config: PipelineConfig,
    fixed_clock,
) -> None:
    src_note = fake_drive.seed_file("src_root", "Ideas.note", b"Great idea")
    target_src_dir = fake_drive.create_folder("src_root", "Brainstorm")
    ocr = FastStubOcr()

    with StateStore(base_config.state_db_path) as state:
        pipeline = NoteSyncPipeline(
            config=base_config,
            drive=fake_drive,
            state=state,
            renderer=FastStubRenderer(),
            ocr_engine=ocr,
            clock=fixed_clock,
        )
        pipeline.run()
        assert ocr.calls == 1
        fake_drive.reset_counters()

        # Move .note in source Drive without changing bytes
        fake_drive.update_file_metadata(
            src_note.file_id,
            name="BigIdeas.note",
            add_parents=[target_src_dir.file_id],
            remove_parents=["src_root"],
        )

        s2 = pipeline.run()
        assert s2.moved == 1
        assert ocr.calls == 1  # No re-OCR!
        assert fake_drive.download_calls == []  # No download!

        # Verify relocated inside mirrored Brainstorm destination folder
        dst_root_children = fake_drive.children_map("dst_root")
        assert "Ideas.pdf" not in dst_root_children
        assert "Brainstorm" in dst_root_children
        brainstorm_children = fake_drive.children_map(dst_root_children["Brainstorm"].file_id)
        assert set(brainstorm_children.keys()) == {"BigIdeas.pdf", "BigIdeas.txt"}


def test_missing_destination_output_is_recreated_automatically(
    fake_drive: FakeDriveBackend,
    base_config: PipelineConfig,
    fixed_clock,
) -> None:
    fake_drive.seed_file("src_root", "Recover.note", b"Must recover")
    ocr = FastStubOcr()

    with StateStore(base_config.state_db_path) as state:
        pipeline = NoteSyncPipeline(
            config=base_config,
            drive=fake_drive,
            state=state,
            renderer=FastStubRenderer(),
            ocr_engine=ocr,
            clock=fixed_clock,
        )
        pipeline.run()
        # Simulate user accidentally deleting the .pdf in destination Drive
        pdf_item = fake_drive.children_map("dst_root")["Recover.pdf"]
        fake_drive.trash_file(pdf_item.file_id)

        s2 = pipeline.run()
        assert s2.recreated == 1
        assert set(fake_drive.children_map("dst_root").keys()) == {
            "Recover.pdf",
            "Recover.txt",
            ".state.db",
        }
