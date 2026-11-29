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

    cfg = load_config(cfg_file, overrides={"max_workers": 2})
    assert cfg.source_folder_id == "yaml_src"
    assert cfg.destination_folder_id == "yaml_dst"
    assert cfg.max_workers == 2  # CLI override beats env and YAML
    assert cfg.ocr_languages == ["eng", "deu"]  # env beats YAML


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
    c1 = PipelineConfig(source_folder_id="s", destination_folder_id="d", ocr_languages=["eng"])
    c2 = PipelineConfig(
        source_folder_id="s", destination_folder_id="d", ocr_languages=["eng", "spa"]
    )
    c3 = PipelineConfig(source_folder_id="s", destination_folder_id="d", vectorize=False)
    c4 = PipelineConfig(
        source_folder_id="s", destination_folder_id="d", use_embedded_recognition=False
    )

    assert c1.use_embedded_recognition is True
    assert c1.compute_pipeline_signature() != c2.compute_pipeline_signature()
    assert c1.compute_pipeline_signature() != c3.compute_pipeline_signature()
    assert c1.compute_pipeline_signature() != c4.compute_pipeline_signature()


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
