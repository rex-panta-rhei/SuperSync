"""Recursive Google Drive .note discovery and incremental sync action planning."""

from __future__ import annotations

import logging
import unicodedata
from collections import Counter, deque

from note_pipeline.drive_client import DriveBackend
from note_pipeline.models import (
    DriveFileRecord,
    DriveFileStatus,
    DriveItem,
    OutputKind,
    PlannedAction,
    SourceNote,
    SyncActionKind,
)
from note_pipeline.state import StateStore

logger = logging.getLogger(__name__)


def sanitize_segment(name: str) -> str:
    """Normalize a Google Drive file or folder name into a safe single path segment."""
    normalized = unicodedata.normalize("NFC", name)
    cleaned = normalized.replace("\x00", "").replace("/", "_").replace("\\", "_").strip()
    if cleaned in {"", ".", ".."}:
        return "_"
    return cleaned


def _strip_note_extension(filename: str) -> str:
    if filename.lower().endswith(".note"):
        return filename[:-5]
    return filename


def scan_source_notes(
    drive: DriveBackend,
    root_folder_id: str,
    *,
    follow_shortcuts: bool = False,
) -> list[SourceNote]:
    """Recursively walk a Google Drive folder and collect all Supernote .note files."""
    root_item = drive.get_item(root_folder_id)
    if root_item is None or root_item.trashed or not root_item.is_folder:
        raise ValueError(f"Source root folder {root_folder_id!r} was not found or is not a folder")

    visited_folders: set[str] = {root_folder_id}
    queue: deque[tuple[str, str]] = deque([(root_folder_id, "")])
    discovered: list[SourceNote] = []

    while queue:
        folder_id, rel_dir = queue.popleft()
        children = drive.list_children(folder_id)
        # Deterministic ordering by name then file_id
        children.sort(key=lambda item: (item.name.lower(), item.file_id))

        folder_notes: list[tuple[DriveItem, str, str]] = []
        for child in children:
            if child.trashed:
                continue

            item = child
            if item.is_shortcut:
                if not follow_shortcuts or not item.shortcut_target_id:
                    continue
                target = drive.get_item(item.shortcut_target_id)
                if target is None or target.trashed:
                    continue
                item = DriveItem(
                    file_id=target.file_id,
                    name=child.name,
                    mime_type=target.mime_type,
                    parents=child.parents,
                    md5_checksum=target.md5_checksum,
                    modified_time=target.modified_time,
                    size_bytes=target.size_bytes,
                    trashed=target.trashed,
                    app_properties=target.app_properties,
                )

            if item.is_folder:
                if item.file_id in visited_folders:
                    logger.warning(
                        "Skipping cyclic folder reference %s (%s)", item.name, item.file_id
                    )
                    continue
                visited_folders.add(item.file_id)
                seg = sanitize_segment(item.name)
                next_rel = f"{rel_dir}/{seg}" if rel_dir else seg
                queue.append((item.file_id, next_rel))
                continue

            if item.name.lower().endswith(".note"):
                safe_name = sanitize_segment(item.name)
                stem = sanitize_segment(_strip_note_extension(safe_name))
                folder_notes.append((item, safe_name, stem))

        # Disambiguate duplicate .note stems inside the same Drive folder
        stem_counts = Counter(stem.lower() for _, _, stem in folder_notes)
        for item, safe_name, stem in folder_notes:
            final_stem = stem
            if stem_counts[stem.lower()] > 1:
                final_stem = f"{stem}__{item.file_id[:6]}"
                logger.warning(
                    "Duplicate .note filename %r in folder %r; disambiguating %s as %s",
                    safe_name,
                    rel_dir or "/",
                    item.file_id,
                    final_stem,
                )
            md5 = item.md5_checksum or f"mtime:{item.modified_time}"
            discovered.append(
                SourceNote(
                    file_id=item.file_id,
                    name=safe_name,
                    rel_dir=rel_dir,
                    stem=final_stem,
                    md5_checksum=md5,
                    modified_time=item.modified_time,
                    size_bytes=item.size_bytes,
                )
            )

    discovered.sort(key=lambda note: (note.rel_dir, note.stem.lower(), note.file_id))
    return discovered


def _outputs_intact_in_drive(
    drive: DriveBackend,
    state: StateStore,
    record: DriveFileRecord,
) -> bool:
    """Return True if both active destination outputs (.pdf and .txt) still exist in Drive."""
    outputs = state.get_managed_outputs_for_source(record.source_file_id, include_archived=False)
    by_kind = {out.output_kind: out for out in outputs}
    if OutputKind.SEARCHABLE_PDF.value not in by_kind or OutputKind.PLAIN_TEXT.value not in by_kind:
        return False

    for out in (
        by_kind[OutputKind.SEARCHABLE_PDF.value],
        by_kind[OutputKind.PLAIN_TEXT.value],
    ):
        item = drive.get_item(out.dest_file_id)
        if item is None or item.trashed:
            return False
    return True


def plan_sync_actions(
    source_notes: list[SourceNote],
    state: StateStore,
    drive: DriveBackend,
    pipeline_signature: str,
    *,
    force: bool = False,
) -> list[PlannedAction]:
    """Compare discovered source .note files against SQLite provenance state."""
    actions: list[PlannedAction] = []
    seen_source_ids: set[str] = set()

    for note in source_notes:
        seen_source_ids.add(note.file_id)
        existing = state.get_drive_file(note.file_id)

        if existing is None or existing.status == DriveFileStatus.ARCHIVED.value:
            actions.append(
                PlannedAction(
                    kind=SyncActionKind.NEW,
                    source_note=note,
                    existing_record=existing,
                    reason="new source .note file",
                )
            )
            continue

        moved = (existing.rel_dir != note.rel_dir) or (existing.stem != note.stem)
        content_changed = existing.source_md5 != note.md5_checksum
        config_changed = existing.pipeline_signature != pipeline_signature
        needs_retry = existing.status in {
            DriveFileStatus.FAILED.value,
            DriveFileStatus.CONFLICT.value,
            DriveFileStatus.ORPHANED_SOURCE_DELETED.value,
        }

        if force or content_changed or config_changed or needs_retry:
            reasons: list[str] = []
            if force:
                reasons.append("forced")
            if content_changed:
                reasons.append("source checksum changed")
            if config_changed:
                reasons.append("render/OCR config changed")
            if needs_retry:
                reasons.append(f"previous status was {existing.status}")
            kind = SyncActionKind.MOVED_AND_MODIFIED if moved else SyncActionKind.MODIFIED
            actions.append(
                PlannedAction(
                    kind=kind,
                    source_note=note,
                    existing_record=existing,
                    reason=", ".join(reasons),
                )
            )
            continue

        if not _outputs_intact_in_drive(drive, state, existing):
            kind = SyncActionKind.MOVED_AND_MODIFIED if moved else SyncActionKind.MODIFIED
            actions.append(
                PlannedAction(
                    kind=kind,
                    source_note=note,
                    existing_record=existing,
                    reason="destination output missing in Google Drive",
                )
            )
            continue

        if moved:
            actions.append(
                PlannedAction(
                    kind=SyncActionKind.MOVED,
                    source_note=note,
                    existing_record=existing,
                    reason=f"moved from {existing.rel_dir or '/'}/{existing.stem}",
                )
            )
            continue

        actions.append(
            PlannedAction(
                kind=SyncActionKind.UNCHANGED,
                source_note=note,
                existing_record=existing,
                reason="checksum and outputs up to date",
            )
        )

    # Detect previously active source files that are no longer present in source Drive.
    # Remember: destination files MUST remain untouched; we only mark them orphaned in DB.
    for active_record in state.list_drive_files(status=DriveFileStatus.ACTIVE.value):
        if active_record.source_file_id not in seen_source_ids:
            actions.append(
                PlannedAction(
                    kind=SyncActionKind.SOURCE_DELETED,
                    source_note=None,
                    existing_record=active_record,
                    reason="deleted in source Drive (destination files preserved)",
                )
            )

    return actions
