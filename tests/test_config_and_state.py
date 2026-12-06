"""Tests for configuration loading/precedence and SQLite StateStore."""

from __future__ import annotations

from pathlib import Path

import pytest

from note_pipeline.config import PipelineConfig, load_config
from note_pipeline.models import DriveFileStatus, OutputKind
from note_pipeline.state import StateStore


def test_config_precedence_yaml_env_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "\n".join(
            [
                "source_folder_id: yaml_src",
                "destination_folder_id: yaml_dst",
                "max_workers: 4",
                "ocr_languages: ['eng', 'fra']",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("NOTE_PIPELINE_MAX_WORKERS", "3")
    monkeypatch.setenv("NOTE_PIPELINE_OCR_LANGUAGES", "eng,deu")
    monkeypatch.setenv("NOTE_PIPELINE_OLLAMA_THINK", "true")

    cfg = load_config(cfg_file, overrides={"max_workers": 2})
    assert cfg.source_folder_id == "yaml_src"
    assert cfg.destination_folder_id == "yaml_dst"
    assert cfg.max_workers == 2  # CLI override beats env and YAML
    assert cfg.ocr_languages == ["eng", "deu"]  # env beats YAML
    assert cfg.ollama_think is True  # bool env var parsed


def test_config_rejects_same_source_and_destination() -> None:
    with pytest.raises(ValueError, match="must be distinct"):
        PipelineConfig(source_folder_id="same_id", destination_folder_id="same_id")

    allowed = PipelineConfig(
        source_folder_id="same_id",
        destination_folder_id="same_id",
        allow_same_source_and_dest=True,
    )
    assert allowed.source_folder_id == "same_id"


def test_pipeline_signature_changes_with_ocr_or_render_settings() -> None:
    # Default backend: Supernote RTR + Ollama Vision LLM fallback
    c_ollama = PipelineConfig(source_folder_id="s", destination_folder_id="d")
    assert c_ollama.use_embedded_recognition is True
    assert c_ollama.ocr_backend == "ollama"
    assert c_ollama.ollama_base_url == "http://localhost:11434"
    assert c_ollama.ollama_model == "qwen2.5vl:7b"
    assert c_ollama.ollama_think is False
    assert c_ollama.ocr_force is False
    assert c_ollama.ocr_pagesegmode is None
    assert c_ollama.ocr_oversample is None
    assert c_ollama.ocr_strip_background is False

    ollama_sig = c_ollama.compute_pipeline_signature()
    for variant in (
        PipelineConfig(source_folder_id="s", destination_folder_id="d", vectorize=False),
        PipelineConfig(
            source_folder_id="s", destination_folder_id="d", use_embedded_recognition=False
        ),
        PipelineConfig(
            source_folder_id="s", destination_folder_id="d", ollama_model="qwen2.5vl:3b"
        ),
        PipelineConfig(source_folder_id="s", destination_folder_id="d", ollama_think=True),
        PipelineConfig(
            source_folder_id="s", destination_folder_id="d", ollama_prompt="Custom prompt"
        ),
        PipelineConfig(source_folder_id="s", destination_folder_id="d", ocr_strip_background=True),
        PipelineConfig(source_folder_id="s", destination_folder_id="d", ocr_backend="tesseract"),
    ):
        assert variant.compute_pipeline_signature() != ollama_sig

    # Tesseract backend signature invalidates on Tesseract-specific settings
    c_tess = PipelineConfig(
        source_folder_id="s",
        destination_folder_id="d",
        ocr_backend="tesseract",
        ocr_languages=["eng"],
    )
    tess_sig = c_tess.compute_pipeline_signature()
    for variant in (
        c_tess.model_copy(update={"ocr_languages": ["eng", "spa"]}),
        c_tess.model_copy(update={"ocr_force": True}),
        c_tess.model_copy(update={"ocr_pagesegmode": 6}),
        c_tess.model_copy(update={"ocr_oversample": 300}),
        c_tess.model_copy(update={"ocr_strip_background": True}),
    ):
        assert variant.compute_pipeline_signature() != tess_sig

    # Trailing slash normalized on ollama_base_url
    c_slash = PipelineConfig(
        source_folder_id="s",
        destination_folder_id="d",
        ollama_base_url="http://gpu-box.local:11434/",
    )
    assert c_slash.ollama_base_url == "http://gpu-box.local:11434"

    with pytest.raises(ValueError):
        PipelineConfig(source_folder_id="s", destination_folder_id="d", ocr_pagesegmode=99)
    with pytest.raises(ValueError):
        PipelineConfig(source_folder_id="s", destination_folder_id="d", ocr_oversample=10)
    with pytest.raises(ValueError):
        PipelineConfig(source_folder_id="s", destination_folder_id="d", ollama_model="   ")
    with pytest.raises(ValueError):
        PipelineConfig(source_folder_id="s", destination_folder_id="d", ollama_base_url=" ")


def test_state_store_publish_orphan_archive_lifecycle(tmp_path: Path) -> None:
    with StateStore(tmp_path / "state.db") as state:
        state.record_successful_publish(
            source_file_id="src_1",
            rel_dir="Work",
            stem="Agenda",
            source_name="Agenda.note",
            source_md5="abc123",
            source_modified="2026-11-27T00:00:00Z",
            pipeline_signature="sig1",
            outputs=[
                ("pdf_1", OutputKind.SEARCHABLE_PDF.value, "dir_w", "Work", "Agenda.pdf", "sha_p"),
                ("txt_1", OutputKind.PLAIN_TEXT.value, "dir_w", "Work", "Agenda.txt", "sha_t"),
            ],
        )

        rec = state.get_drive_file("src_1")
        assert rec is not None
        assert rec.status == DriveFileStatus.ACTIVE.value
        assert len(state.get_managed_outputs_for_source("src_1")) == 2

        state.mark_source_deleted("src_1")
        rec2 = state.get_drive_file("src_1")
        assert rec2 is not None
        assert rec2.status == DriveFileStatus.ORPHANED_SOURCE_DELETED.value
        assert len(state.get_managed_outputs_for_source("src_1")) == 2

        state.mark_outputs_archived(
            {"pdf_1": "Agenda_2026-11-27.pdf", "txt_1": "Agenda_2026-11-27.txt"},
            {"src_1"},
        )
        rec3 = state.get_drive_file("src_1")
        assert rec3 is not None
        assert rec3.status == DriveFileStatus.ARCHIVED.value
        assert state.get_managed_outputs_for_source("src_1", include_archived=False) == []
        archived = state.get_managed_outputs_for_source("src_1", include_archived=True)
        assert {o.dest_name for o in archived} == {
            "Agenda_2026-11-27.pdf",
            "Agenda_2026-11-27.txt",
        }


def test_resolved_state_db_path_partitions_by_destination_folder(tmp_path: Path) -> None:
    base_db = tmp_path / "state_root" / "state.db"
    c_a = PipelineConfig(
        source_folder_id="src_1", destination_folder_id="dest_folder_A", state_db_path=base_db
    )
    c_b = PipelineConfig(
        source_folder_id="src_1", destination_folder_id="dest_folder_B", state_db_path=base_db
    )
    c_unsafe = PipelineConfig(
        source_folder_id="src_1",
        destination_folder_id="folder/with spaces:and*chars",
        state_db_path=base_db,
    )

    path_a = c_a.resolved_state_db_path()
    path_b = c_b.resolved_state_db_path()
    assert path_a == tmp_path / "state_root" / "dest_folder_A" / "state.db"
    assert path_b == tmp_path / "state_root" / "dest_folder_B" / "state.db"
    assert path_a != path_b

    # Idempotent if state_db_path is already inside the destination partition
    c_already = c_a.model_copy(update={"state_db_path": path_a})
    assert c_already.resolved_state_db_path() == path_a

    # Unsafe folder ID characters are sanitized into a single path segment
    unsafe_resolved = c_unsafe.resolved_state_db_path()
    assert unsafe_resolved.parent.parent == tmp_path / "state_root"
    assert "/" not in unsafe_resolved.parent.name
    assert unsafe_resolved.name == "state.db"

    # Toggling sync_state_to_dest must NOT invalidate render/OCR pipeline signature
    c_no_sync = c_a.model_copy(update={"sync_state_to_dest": False})
    assert c_a.compute_pipeline_signature() == c_no_sync.compute_pipeline_signature()


def test_export_snapshot_and_remote_state_pull_push_lifecycle(
    fake_drive,
    tmp_path: Path,
) -> None:
    import os
    from datetime import UTC, datetime

    from note_pipeline.state import (
        REMOTE_STATE_DB_NAME,
        find_remote_state_db,
        open_state_store,
        pull_state_db_from_dest,
        push_state_db_to_dest,
    )

    cfg_a = PipelineConfig(
        source_folder_id="src_root",
        destination_folder_id="dst_root",
        state_db_path=tmp_path / "host_a" / "state.db",
    )

    # 1. Host A writes state in WAL mode and pushes a clean snapshot to dst_root/.state.db
    with open_state_store(cfg_a, fake_drive) as state_a:
        assert state_a.db_path == tmp_path / "host_a" / "dst_root" / "state.db"
        state_a.upsert_drive_file(
            source_file_id="s1",
            rel_dir="",
            stem="Note1",
            source_name="Note1.note",
            source_md5="md5_1",
            source_modified="2026-11-27T10:00:00Z",
            pipeline_signature="sig1",
            status=DriveFileStatus.ACTIVE.value,
        )
        uploaded = push_state_db_to_dest(fake_drive, state_a, "dst_root")
        assert uploaded.name == REMOTE_STATE_DB_NAME
        assert uploaded.app_properties["managed_by"] == "note_ocr_pipeline"
        assert uploaded.app_properties["output_kind"] == "state_db"

        # Subsequent push updates the existing remote file in place (same file_id)
        state_a.upsert_drive_file(
            source_file_id="s2",
            rel_dir="",
            stem="Note2",
            source_name="Note2.note",
            source_md5="md5_2",
            source_modified="2026-11-27T11:00:00Z",
            pipeline_signature="sig1",
            status=DriveFileStatus.ACTIVE.value,
        )
        updated = push_state_db_to_dest(fake_drive, state_a, "dst_root")
        assert updated.file_id == uploaded.file_id

    # 2. Fresh Host B bootstraps local partitioned state.db from remote .state.db
    cfg_b = PipelineConfig(
        source_folder_id="src_root",
        destination_folder_id="dst_root",
        state_db_path=tmp_path / "host_b" / "state.db",
    )
    local_b = cfg_b.resolved_state_db_path()
    assert not local_b.exists()

    with open_state_store(cfg_b, fake_drive) as state_b:
        assert local_b.exists()
        assert state_b.get_drive_file("s1") is not None
        assert state_b.get_drive_file("s2") is not None

    # 3. Host B does NOT pull an older remote copy over a newer local state
    remote_item = find_remote_state_db(fake_drive, "dst_root")
    assert remote_item is not None
    newer_ts = datetime(2026, 12, 1, 0, 0, tzinfo=UTC).timestamp()
    os.utime(local_b, (newer_ts, newer_ts))
    assert pull_state_db_from_dest(fake_drive, "dst_root", local_b) is False

    # 4. Corrupt remote .state.db is rejected without clobbering existing local DB
    fake_drive.modify_file_bytes(
        remote_item.file_id,
        b"NOT_A_SQLITE_FILE",
        modified_time="2027-01-01T00:00:00Z",
    )
    assert pull_state_db_from_dest(fake_drive, "dst_root", local_b) is False
    with StateStore(local_b) as state_b_check:
        assert state_b_check.get_drive_file("s1") is not None
