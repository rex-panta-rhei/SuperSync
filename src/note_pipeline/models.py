"""Core domain models for Google Drive sync, OCR processing, and provenance state."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path


class SyncActionKind(StrEnum):
    NEW = "new"
    MODIFIED = "modified"
    MOVED = "moved"
    MOVED_AND_MODIFIED = "moved_and_modified"
    UNCHANGED = "unchanged"
    SOURCE_DELETED = "source_deleted"


class DriveFileStatus(StrEnum):
    ACTIVE = "active"
    ORPHANED_SOURCE_DELETED = "orphaned_source_deleted"
    ARCHIVED = "archived"
    FAILED = "failed"
    CONFLICT = "conflict"


class OutputKind(StrEnum):
    SEARCHABLE_PDF = "searchable_pdf"
    PLAIN_TEXT = "plain_text"


@dataclass(frozen=True)
class DriveItem:
    """Representation of a Google Drive file or folder."""

    file_id: str
    name: str
    mime_type: str
    parents: tuple[str, ...] = ()
    md5_checksum: str | None = None
    modified_time: str = ""
    size_bytes: int | None = None
    trashed: bool = False
    app_properties: dict[str, str] = field(default_factory=dict)
    shortcut_target_id: str | None = None
    shortcut_target_mime_type: str | None = None

    @property
    def is_folder(self) -> bool:
        return self.mime_type == "application/vnd.google-apps.folder"

    @property
    def is_shortcut(self) -> bool:
        return self.mime_type == "application/vnd.google-apps.shortcut"


@dataclass(frozen=True)
class SourceNote:
    """Discovered Supernote .note file in the source Google Drive tree."""

    file_id: str
    name: str
    rel_dir: str  # Normalized POSIX relative path ('' for root)
    stem: str  # Filename without .note extension (disambiguated if duplicate in folder)
    md5_checksum: str
    modified_time: str
    size_bytes: int | None = None

    @property
    def rel_note_path(self) -> str:
        return f"{self.rel_dir}/{self.name}" if self.rel_dir else self.name

    @property
    def pdf_name(self) -> str:
        return f"{self.stem}.pdf"

    @property
    def txt_name(self) -> str:
        return f"{self.stem}.txt"


@dataclass(frozen=True)
class DriveFileRecord:
    """Persisted provenance record for a source .note file."""

    source_file_id: str
    rel_dir: str
    stem: str
    source_name: str
    source_md5: str
    source_modified: str
    pipeline_signature: str
    status: str
    last_synced_at: str
    last_error: str | None = None


@dataclass(frozen=True)
class ManagedOutputRecord:
    """Persisted record for a pipeline-managed file in the destination Google Drive."""

    dest_file_id: str
    source_file_id: str
    output_kind: str
    dest_folder_id: str
    dest_rel_dir: str
    dest_name: str
    is_archived: bool
    content_sha256: str
    updated_at: str


@dataclass(frozen=True)
class PlannedAction:
    """Classification of work required for a single source file."""

    kind: SyncActionKind
    source_note: SourceNote | None = None
    existing_record: DriveFileRecord | None = None
    reason: str = ""

    @property
    def display_path(self) -> str:
        if self.source_note is not None:
            return self.source_note.rel_note_path
        if self.existing_record is not None:
            prefix = f"{self.existing_record.rel_dir}/" if self.existing_record.rel_dir else ""
            return f"{prefix}{self.existing_record.source_name}"
        return "<unknown>"


@dataclass(frozen=True)
class RecognizedWord:
    """A single recognized word with optional bounding box from Supernote JIIX data."""

    text: str
    x: float | None = None
    y: float | None = None
    width: float | None = None
    height: float | None = None


@dataclass(frozen=True)
class PageRecognition:
    """Embedded Supernote Real-Time Recognition (RTR) text extracted for a single page."""

    page_index: int
    text: str
    words: tuple[RecognizedWord, ...] = ()
    coord_width: float | None = None
    coord_height: float | None = None


@dataclass(frozen=True)
class RenderResult:
    """Output metadata from rendering a .note file to a temporary PDF."""

    temp_pdf_path: Path
    page_count: int
    embedded_pages: dict[int, PageRecognition] = field(default_factory=dict)
    strokes_only_images: dict[int, Path] = field(default_factory=dict)
    ocr_page_images: dict[int, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class OcrResult:
    """Output metadata from local offline OCR / hybrid recognition processing."""

    pdf_path: Path
    txt_path: Path
    page_count: int
    extracted_chars: int
    embedded_text_pages: int = 0
    ocr_fallback_pages: int = 0


@dataclass
class PublishResult:
    """Outcome of publishing outputs to the mirrored destination Google Drive."""

    action_taken: str
    dest_folder_id: str = ""
    dest_rel_dir: str = ""
    pdf_file_id: str | None = None
    txt_file_id: str | None = None
    pdf_name: str = ""
    txt_name: str = ""
    pdf_sha256: str = ""
    txt_sha256: str = ""
    archived_collisions: list[str] = field(default_factory=list)
    conflict_reason: str | None = None


@dataclass
class FileOutcome:
    """Per-file outcome captured in RunSummary."""

    path: str
    action: SyncActionKind
    status: str  # 'ok' | 'skipped' | 'conflict' | 'failed' | 'dry_run' | 'orphaned'
    detail: str = ""
    archived_collisions: list[str] = field(default_factory=list)


@dataclass
class RunSummary:
    """Aggregate metrics and detailed per-file results for a sync run."""

    run_id: str
    dry_run: bool
    scanned: int = 0
    processed: int = 0
    recreated: int = 0
    moved: int = 0
    archived_collisions: int = 0
    orphaned: int = 0
    skipped: int = 0
    conflicts: int = 0
    failed: int = 0
    outcomes: list[FileOutcome] = field(default_factory=list)


@dataclass(frozen=True)
class SyncProgressEvent:
    """Progress update emitted during NoteSyncPipeline.run()."""

    stage: str  # "scanning" | "planned" | "file_start" | "file_done" | "state_sync" | "done"
    total: int = 0
    completed: int = 0
    path: str = ""
    action: SyncActionKind | None = None
    status: str = ""
    detail: str = ""
