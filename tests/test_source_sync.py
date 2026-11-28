"""Tests for recursive source Google Drive .note discovery and sync planning."""

from __future__ import annotations

from pathlib import Path

from note_pipeline.drive_client import FOLDER_MIME_TYPE
from note_pipeline.models import OutputKind, SyncActionKind
from note_pipeline.source_sync import plan_sync_actions, sanitize_segment, scan_source_notes
from note_pipeline.state import StateStore
from tests.conftest import FakeDriveBackend


def test_recursive_scan_filters_notes_and_handles_duplicates(fake_drive: FakeDriveBackend) -> None:
    sub_work = fake_drive.create_folder("src_root", "Work")
    sub_deep = fake_drive.create_folder(sub_work.file_id, "2026")

    fake_drive.seed_file("src_root", "RootNote.note", b"root")
    fake_drive.seed_file("src_root", "IgnoreMe.pdf", b"pdf")
    fake_drive.seed_file(sub_work.file_id, "UpperCase.NOTE", b"upper")
    # Duplicate filename in same folder (permitted by Google Drive)
    n1 = fake_drive.seed_file(sub_deep.file_id, "Dup.note", b"v1", file_id="dup_aaa111")
    n2 = fake_drive.seed_file(sub_deep.file_id, "Dup.note", b"v2", file_id="dup_bbb222")
    # Trashed file should be ignored
    trashed = fake_drive.seed_file(sub_deep.file_id, "Deleted.note", b"gone")
    fake_drive.delete_source_file(trashed.file_id)

    notes = scan_source_notes(fake_drive, "src_root")
    assert len(notes) == 4
    by_id = {n.file_id: n for n in notes}

    assert any(n.rel_dir == "" and n.stem == "RootNote" for n in notes)
    assert any(n.rel_dir == "Work" and n.stem == "UpperCase" for n in notes)
    assert by_id[n1.file_id].rel_dir == "Work/2026"
    assert by_id[n1.file_id].stem == "Dup__dup_aa"
    assert by_id[n2.file_id].stem == "Dup__dup_bb"


def test_shortcut_cycle_guard(fake_drive: FakeDriveBackend) -> None:
    sub = fake_drive.create_folder("src_root", "Loop")
    fake_drive.seed_file(sub.file_id, "Inside.note", b"ok")
    # Cycle shortcut pointing back to src_root
    fake_drive.seed_shortcut(sub.file_id, "BackToRoot", "src_root", FOLDER_MIME_TYPE)

    notes = scan_source_notes(fake_drive, "src_root", follow_shortcuts=True)
    assert len(notes) == 1
    assert notes[0].stem == "Inside"


def test_sanitize_segment_blocks_traversal() -> None:
    assert sanitize_segment("..") == "_"
    assert sanitize_segment(".") == "_"
    assert sanitize_segment("a/b\\c\x00") == "a_b_c"


def test_plan_sync_actions_classifications(fake_drive: FakeDriveBackend, tmp_path: Path) -> None:
    sub = fake_drive.create_folder("src_root", "Projects")
    f_unchanged = fake_drive.seed_file("src_root", "Unchanged.note", b"same")
    f_modified = fake_drive.seed_file("src_root", "Changed.note", b"new_bytes")
    f_moved = fake_drive.seed_file(sub.file_id, "Moved.note", b"moved_bytes")
    fake_drive.seed_file("src_root", "BrandNew.note", b"fresh")

    # Seed corresponding destination files for unchanged & moved
    u_pdf = fake_drive.seed_file("dst_root", "Unchanged.pdf", b"pdf")
    u_txt = fake_drive.seed_file("dst_root", "Unchanged.txt", b"txt")
    m_pdf = fake_drive.seed_file("dst_root", "Moved.pdf", b"pdf")
    m_txt = fake_drive.seed_file("dst_root", "Moved.txt", b"txt")
    d_pdf = fake_drive.seed_file("dst_root", "Gone.pdf", b"pdf")
    d_txt = fake_drive.seed_file("dst_root", "Gone.txt", b"txt")

    with StateStore(tmp_path / "state.db") as state:
        sig = "sig_v1"
        state.record_successful_publish(
            source_file_id=f_unchanged.file_id,
            rel_dir="",
            stem="Unchanged",
            source_name="Unchanged.note",
            source_md5=f_unchanged.md5_checksum or "",
            source_modified=f_unchanged.modified_time,
            pipeline_signature=sig,
            outputs=[
                (
                    u_pdf.file_id,
                    OutputKind.SEARCHABLE_PDF.value,
                    "dst_root",
                    "",
                    "Unchanged.pdf",
                    "h1",
                ),
                (u_txt.file_id, OutputKind.PLAIN_TEXT.value, "dst_root", "", "Unchanged.txt", "h2"),
            ],
        )
        state.record_successful_publish(
            source_file_id=f_modified.file_id,
            rel_dir="",
            stem="Changed",
            source_name="Changed.note",
            source_md5="old_md5",
            source_modified="2026-11-26T00:00:00Z",
            pipeline_signature=sig,
            outputs=[],
        )
        state.record_successful_publish(
            source_file_id=f_moved.file_id,
            rel_dir="",
            stem="Moved",
            source_name="Moved.note",
            source_md5=f_moved.md5_checksum or "",
            source_modified=f_moved.modified_time,
            pipeline_signature=sig,
            outputs=[
                (m_pdf.file_id, OutputKind.SEARCHABLE_PDF.value, "dst_root", "", "Moved.pdf", "h3"),
                (m_txt.file_id, OutputKind.PLAIN_TEXT.value, "dst_root", "", "Moved.txt", "h4"),
            ],
        )
        state.record_successful_publish(
            source_file_id="deleted_src_id",
            rel_dir="",
            stem="Gone",
            source_name="Gone.note",
            source_md5="md5_gone",
            source_modified="2026-11-25T00:00:00Z",
            pipeline_signature=sig,
            outputs=[
                (d_pdf.file_id, OutputKind.SEARCHABLE_PDF.value, "dst_root", "", "Gone.pdf", "h5"),
                (d_txt.file_id, OutputKind.PLAIN_TEXT.value, "dst_root", "", "Gone.txt", "h6"),
            ],
        )

        notes = scan_source_notes(fake_drive, "src_root")
        actions = plan_sync_actions(notes, state, fake_drive, sig)
        by_path = {a.display_path: a.kind for a in actions}

        assert by_path["Unchanged.note"] == SyncActionKind.UNCHANGED
        assert by_path["Changed.note"] == SyncActionKind.MODIFIED
        assert by_path["Projects/Moved.note"] == SyncActionKind.MOVED
        assert by_path["BrandNew.note"] == SyncActionKind.NEW
        assert by_path["Gone.note"] == SyncActionKind.SOURCE_DELETED
