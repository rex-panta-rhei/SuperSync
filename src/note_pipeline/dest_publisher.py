"""Mirrored Google Drive publisher with destination-only preservation and date-postfix archiving."""

from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from note_pipeline.config import PipelineConfig
from note_pipeline.drive_client import FOLDER_MIME_TYPE, DriveBackend
from note_pipeline.models import (
    DriveFileRecord,
    DriveFileStatus,
    DriveItem,
    ManagedOutputRecord,
    OutputKind,
    PublishResult,
    SourceNote,
)
from note_pipeline.state import StateStore

logger = logging.getLogger(__name__)

MANAGED_BY_KEY = "managed_by"
MANAGED_BY_VALUE = "note_ocr_pipeline"
SOURCE_FILE_ID_KEY = "source_file_id"
OUTPUT_KIND_KEY = "output_kind"
ARCHIVED_ON_KEY = "archived_on"

PDF_MIME_TYPE = "application/pdf"
TXT_MIME_TYPE = "text/plain"


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DestinationPublisher:
    """Publishes searchable PDFs and plain-text files into a mirrored Google Drive folder.

    Preservation guarantees:
    - Never deletes destination-only files or files from deleted sources.
    - Reuses existing destination folders so destination-only files coexist in place.
    - On delete-then-recreate collisions (a new source file matching preserved outputs
      from a deleted source), renames the prior outputs with a synchronized date postfix
      (e.g. `<stem>_YYYY-MM-DD.pdf` / `<stem>_YYYY-MM-DD.txt`) and writes the new outputs
      using the canonical names.
    """

    def __init__(
        self,
        drive: DriveBackend,
        state: StateStore,
        config: PipelineConfig,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.drive = drive
        self.state = state
        self.config = config
        self._clock = clock
        self._folder_lock = threading.Lock()
        self._publish_locks_guard = threading.Lock()
        self._folder_publish_locks: dict[str, threading.Lock] = {}

    def _get_publish_lock(self, folder_id: str) -> threading.Lock:
        with self._publish_locks_guard:
            lock = self._folder_publish_locks.get(folder_id)
            if lock is None:
                lock = threading.Lock()
                self._folder_publish_locks[folder_id] = lock
            return lock

    def _current_date_str(self) -> str:
        if self._clock is not None:
            now = self._clock()
        elif self.config.collision_timezone == "utc":
            now = datetime.now(UTC)
        else:
            now = datetime.now().astimezone()
        return now.strftime(self.config.collision_date_format)

    def ensure_folder_path(self, rel_dir: str) -> str:
        """Ensure mirrored folder path exists under destination_folder_id."""
        if not rel_dir:
            root = self.drive.get_item(self.config.destination_folder_id)
            if root is None or root.trashed or not root.is_folder:
                raise ValueError(
                    f"Destination root folder {self.config.destination_folder_id!r} "
                    "was not found or is not a folder"
                )
            return self.config.destination_folder_id

        with self._folder_lock:
            parent_id = self.config.destination_folder_id
            segments = [seg for seg in rel_dir.split("/") if seg]
            built_parts: list[str] = []

            for seg in segments:
                built_parts.append(seg)
                prefix = "/".join(built_parts)

                cached_id = self.state.get_cached_dest_folder(prefix)
                if cached_id is not None:
                    cached_item = self.drive.get_item(cached_id)
                    if (
                        cached_item is not None
                        and not cached_item.trashed
                        and cached_item.is_folder
                        and (not cached_item.parents or parent_id in cached_item.parents)
                    ):
                        parent_id = cached_id
                        continue
                    self.state.invalidate_dest_folder(prefix)

                existing_folders = [
                    item
                    for item in self.drive.find_children_by_name(
                        parent_id, seg, mime_type=FOLDER_MIME_TYPE
                    )
                    if not item.trashed and item.is_folder
                ]
                if existing_folders:
                    existing_folders.sort(key=lambda it: it.file_id)
                    folder_id = existing_folders[0].file_id
                else:
                    created = self.drive.create_folder(
                        parent_id,
                        seg,
                        app_properties={MANAGED_BY_KEY: MANAGED_BY_VALUE},
                    )
                    folder_id = created.file_id

                self.state.set_cached_dest_folder(prefix, folder_id)
                parent_id = folder_id

            return parent_id

    def _is_managed_item(self, item: DriveItem) -> tuple[bool, ManagedOutputRecord | None]:
        record = self.state.get_managed_output_by_dest_id(item.file_id)
        if record is not None:
            return True, record
        if item.app_properties.get(MANAGED_BY_KEY) == MANAGED_BY_VALUE:
            return True, None
        return False, None

    @staticmethod
    def _choose_synchronized_dated_names(
        existing_names: set[str],
        stem: str,
        date_str: str,
    ) -> tuple[str, str]:
        """Choose free synchronized `<stem>_<date>[_N].pdf` and `.txt` names."""
        attempt = 1
        while True:
            suffix = f"_{date_str}" if attempt == 1 else f"_{date_str}_{attempt}"
            pdf_candidate = f"{stem}{suffix}.pdf"
            txt_candidate = f"{stem}{suffix}.txt"
            if pdf_candidate not in existing_names and txt_candidate not in existing_names:
                return pdf_candidate, txt_candidate
            attempt += 1

    def _resolve_target_collisions(
        self,
        *,
        dest_folder_id: str,
        source_note: SourceNote,
        own_dest_ids: set[str],
    ) -> tuple[str, str, list[str], str | None]:
        """Inspect target Drive folder for collisions and archive prior outputs if needed.

        Returns:
            (target_pdf_name, target_txt_name, archived_descriptions, conflict_reason)
        """
        children = [item for item in self.drive.list_children(dest_folder_id) if not item.trashed]
        existing_names = {item.name for item in children}

        canonical_pdf = source_note.pdf_name
        canonical_txt = source_note.txt_name

        colliding_items = [
            item
            for item in children
            if item.name in {canonical_pdf, canonical_txt} and item.file_id not in own_dest_ids
        ]

        if not colliding_items:
            return canonical_pdf, canonical_txt, [], None

        managed_collisions: list[tuple[DriveItem, ManagedOutputRecord | None]] = []
        unmanaged_collisions: list[DriveItem] = []

        for item in colliding_items:
            is_managed, record = self._is_managed_item(item)
            if is_managed:
                managed_collisions.append((item, record))
            else:
                unmanaged_collisions.append(item)

        date_str = self._current_date_str()

        # Handle unmanaged (true destination-only) file collisions according to policy.
        if unmanaged_collisions:
            policy = self.config.unmanaged_collision_policy
            if policy == "skip":
                names = ", ".join(sorted(item.name for item in unmanaged_collisions))
                reason = (
                    f"Destination-only file collision at {source_note.rel_dir or '/'}: "
                    f"{names} (preserved untouched)"
                )
                return canonical_pdf, canonical_txt, [], reason

            if policy == "postfix_new":
                new_pdf, new_txt = self._choose_synchronized_dated_names(
                    existing_names, source_note.stem, date_str
                )
                return new_pdf, new_txt, [], None

            # policy == "postfix_existing": fall through and rename unmanaged alongside managed
            for item in unmanaged_collisions:
                managed_collisions.append((item, None))

        # Archive colliding managed (deleted-source / prior) items with a synchronized date postfix
        # so the newly synced file can claim the canonical names.
        archived_descriptions: list[str] = []
        renamed_outputs: dict[str, str] = {}
        archived_source_ids: set[str] = set()

        # Group by prior source_file_id so PDF + TXT pairs receive the same date suffix
        grouped: dict[str, list[tuple[DriveItem, ManagedOutputRecord | None]]] = {}
        for item, record in managed_collisions:
            prior_src = (
                record.source_file_id
                if record is not None
                else item.app_properties.get(SOURCE_FILE_ID_KEY, f"unmanaged:{item.file_id}")
            )
            grouped.setdefault(prior_src, []).append((item, record))

        for group_key, pairs in grouped.items():
            dated_pdf, dated_txt = self._choose_synchronized_dated_names(
                existing_names, source_note.stem, date_str
            )
            existing_names.add(dated_pdf)
            existing_names.add(dated_txt)

            # Track used names within this group in case Drive has duplicate filenames
            used_in_group: set[str] = set()
            for item, record in pairs:
                if item.name == canonical_pdf:
                    new_name = dated_pdf
                elif item.name == canonical_txt:
                    new_name = dated_txt
                else:
                    continue

                if new_name in used_in_group:
                    # Extra duplicate in Drive with same canonical name: pick next free suffix
                    alt_pdf, alt_txt = self._choose_synchronized_dated_names(
                        existing_names, source_note.stem, date_str
                    )
                    existing_names.add(alt_pdf)
                    existing_names.add(alt_txt)
                    new_name = alt_pdf if item.name == canonical_pdf else alt_txt

                used_in_group.add(new_name)

                updated_props = dict(item.app_properties)
                updated_props[ARCHIVED_ON_KEY] = date_str
                self.drive.update_file_metadata(
                    item.file_id,
                    name=new_name,
                    app_properties=updated_props,
                )
                archived_descriptions.append(f"{item.name} -> {new_name}")
                if record is not None:
                    renamed_outputs[item.file_id] = new_name
                    archived_source_ids.add(record.source_file_id)
                elif not group_key.startswith("unmanaged:"):
                    archived_source_ids.add(group_key)

        if renamed_outputs or archived_source_ids:
            self.state.mark_outputs_archived(renamed_outputs, archived_source_ids)

        return canonical_pdf, canonical_txt, archived_descriptions, None

    @staticmethod
    def _output_properties(source_file_id: str, output_kind: OutputKind) -> dict[str, str]:
        return {
            MANAGED_BY_KEY: MANAGED_BY_VALUE,
            SOURCE_FILE_ID_KEY: source_file_id,
            OUTPUT_KIND_KEY: output_kind.value,
        }

    def publish_outputs(
        self,
        *,
        source_note: SourceNote,
        pdf_path: Path,
        txt_path: Path,
        pipeline_signature: str,
        existing_record: DriveFileRecord | None = None,
    ) -> PublishResult:
        """Upload or recreate searchable PDF and extracted TXT in destination Google Drive."""
        dest_folder_id = self.ensure_folder_path(source_note.rel_dir)

        with self._get_publish_lock(dest_folder_id):
            existing_outputs = (
                self.state.get_managed_outputs_for_source(
                    source_note.file_id, include_archived=False
                )
                if existing_record is not None
                and existing_record.status != DriveFileStatus.ARCHIVED.value
                else []
            )
            by_kind = {out.output_kind: out for out in existing_outputs}
            own_dest_ids = {out.dest_file_id for out in existing_outputs}

            target_pdf_name, target_txt_name, archived, conflict_reason = (
                self._resolve_target_collisions(
                    dest_folder_id=dest_folder_id,
                    source_note=source_note,
                    own_dest_ids=own_dest_ids,
                )
            )

            if conflict_reason is not None:
                self.state.upsert_drive_file(
                    source_file_id=source_note.file_id,
                    rel_dir=source_note.rel_dir,
                    stem=source_note.stem,
                    source_name=source_note.name,
                    source_md5=source_note.md5_checksum,
                    source_modified=source_note.modified_time,
                    pipeline_signature=pipeline_signature,
                    status=DriveFileStatus.CONFLICT.value,
                    last_error=conflict_reason,
                )
                return PublishResult(
                    action_taken="conflict",
                    dest_folder_id=dest_folder_id,
                    dest_rel_dir=source_note.rel_dir,
                    conflict_reason=conflict_reason,
                )

            pdf_sha256 = compute_sha256(pdf_path)
            txt_sha256 = compute_sha256(txt_path)

            replaced_ids: list[str] = []
            pdf_item, pdf_replaced = self._publish_single_file(
                existing_output=by_kind.get(OutputKind.SEARCHABLE_PDF.value),
                dest_folder_id=dest_folder_id,
                target_name=target_pdf_name,
                local_path=pdf_path,
                mime_type=PDF_MIME_TYPE,
                app_properties=self._output_properties(
                    source_note.file_id, OutputKind.SEARCHABLE_PDF
                ),
            )
            if pdf_replaced:
                replaced_ids.append(pdf_replaced)

            txt_item, txt_replaced = self._publish_single_file(
                existing_output=by_kind.get(OutputKind.PLAIN_TEXT.value),
                dest_folder_id=dest_folder_id,
                target_name=target_txt_name,
                local_path=txt_path,
                mime_type=TXT_MIME_TYPE,
                app_properties=self._output_properties(source_note.file_id, OutputKind.PLAIN_TEXT),
            )
            if txt_replaced:
                replaced_ids.append(txt_replaced)

            self.state.record_successful_publish(
                source_file_id=source_note.file_id,
                rel_dir=source_note.rel_dir,
                stem=source_note.stem,
                source_name=source_note.name,
                source_md5=source_note.md5_checksum,
                source_modified=source_note.modified_time,
                pipeline_signature=pipeline_signature,
                outputs=[
                    (
                        pdf_item.file_id,
                        OutputKind.SEARCHABLE_PDF.value,
                        dest_folder_id,
                        source_note.rel_dir,
                        target_pdf_name,
                        pdf_sha256,
                    ),
                    (
                        txt_item.file_id,
                        OutputKind.PLAIN_TEXT.value,
                        dest_folder_id,
                        source_note.rel_dir,
                        target_txt_name,
                        txt_sha256,
                    ),
                ],
                replaced_dest_ids=replaced_ids,
            )

            action_taken = "recreated" if existing_outputs else "uploaded"
            return PublishResult(
                action_taken=action_taken,
                dest_folder_id=dest_folder_id,
                dest_rel_dir=source_note.rel_dir,
                pdf_file_id=pdf_item.file_id,
                txt_file_id=txt_item.file_id,
                pdf_name=target_pdf_name,
                txt_name=target_txt_name,
                pdf_sha256=pdf_sha256,
                txt_sha256=txt_sha256,
                archived_collisions=archived,
            )

    def _publish_single_file(
        self,
        *,
        existing_output: ManagedOutputRecord | None,
        dest_folder_id: str,
        target_name: str,
        local_path: Path,
        mime_type: str,
        app_properties: dict[str, str],
    ) -> tuple[DriveItem, str | None]:
        """Upload or update a single output file in Google Drive.

        Returns `(drive_item, replaced_old_dest_id)`.
        """
        existing_drive_item: DriveItem | None = None
        if existing_output is not None:
            candidate = self.drive.get_item(existing_output.dest_file_id)
            if candidate is not None and not candidate.trashed:
                existing_drive_item = candidate

        if existing_drive_item is None:
            created = self.drive.upload_file(
                dest_folder_id,
                target_name,
                local_path,
                mime_type=mime_type,
                app_properties=app_properties,
            )
            old_id = existing_output.dest_file_id if existing_output is not None else None
            return created, old_id

        if self.config.update_strategy == "replace_file":
            # Upload new version first so a failed upload never leaves destination missing.
            created = self.drive.upload_file(
                dest_folder_id,
                target_name,
                local_path,
                mime_type=mime_type,
                app_properties=app_properties,
            )
            self.drive.trash_file(existing_drive_item.file_id)
            return created, existing_drive_item.file_id

        # Default: update_in_place (recreates file content while preserving Drive ID & history)
        current_parents = list(existing_drive_item.parents)
        if dest_folder_id not in current_parents:
            self.drive.update_file_metadata(
                existing_drive_item.file_id,
                name=target_name,
                add_parents=[dest_folder_id],
                remove_parents=current_parents or None,
                app_properties=app_properties,
            )

        updated = self.drive.update_file_content(
            existing_drive_item.file_id,
            local_path,
            mime_type=mime_type,
            name=target_name,
            app_properties=app_properties,
        )
        return updated, None

    def move_outputs_without_reocr(
        self,
        *,
        source_note: SourceNote,
        existing_record: DriveFileRecord,
        pipeline_signature: str,
    ) -> PublishResult:
        """Relocate/rename managed destination outputs when source moved without content changes."""
        dest_folder_id = self.ensure_folder_path(source_note.rel_dir)

        with self._get_publish_lock(dest_folder_id):
            existing_outputs = self.state.get_managed_outputs_for_source(
                source_note.file_id, include_archived=False
            )
            by_kind = {out.output_kind: out for out in existing_outputs}
            own_dest_ids = {out.dest_file_id for out in existing_outputs}

            target_pdf_name, target_txt_name, archived, conflict_reason = (
                self._resolve_target_collisions(
                    dest_folder_id=dest_folder_id,
                    source_note=source_note,
                    own_dest_ids=own_dest_ids,
                )
            )
            if conflict_reason is not None:
                self.state.upsert_drive_file(
                    source_file_id=source_note.file_id,
                    rel_dir=existing_record.rel_dir,
                    stem=existing_record.stem,
                    source_name=existing_record.source_name,
                    source_md5=existing_record.source_md5,
                    source_modified=existing_record.source_modified,
                    pipeline_signature=existing_record.pipeline_signature,
                    status=DriveFileStatus.CONFLICT.value,
                    last_error=conflict_reason,
                )
                return PublishResult(
                    action_taken="conflict",
                    dest_folder_id=dest_folder_id,
                    dest_rel_dir=source_note.rel_dir,
                    conflict_reason=conflict_reason,
                )

            pdf_rec = by_kind[OutputKind.SEARCHABLE_PDF.value]
            txt_rec = by_kind[OutputKind.PLAIN_TEXT.value]

            for rec, new_name in ((pdf_rec, target_pdf_name), (txt_rec, target_txt_name)):
                drive_item = self.drive.get_item(rec.dest_file_id)
                if drive_item is None or drive_item.trashed:
                    raise RuntimeError(
                        f"Expected managed output {rec.dest_file_id} missing during move"
                    )
                old_parents = list(drive_item.parents)
                add_parents = [dest_folder_id] if dest_folder_id not in old_parents else None
                remove_parents = (
                    [p for p in old_parents if p != dest_folder_id]
                    if dest_folder_id not in old_parents
                    else None
                )
                self.drive.update_file_metadata(
                    rec.dest_file_id,
                    name=new_name,
                    add_parents=add_parents,
                    remove_parents=remove_parents or None,
                )

            self.state.record_successful_publish(
                source_file_id=source_note.file_id,
                rel_dir=source_note.rel_dir,
                stem=source_note.stem,
                source_name=source_note.name,
                source_md5=source_note.md5_checksum,
                source_modified=source_note.modified_time,
                pipeline_signature=pipeline_signature,
                outputs=[
                    (
                        pdf_rec.dest_file_id,
                        OutputKind.SEARCHABLE_PDF.value,
                        dest_folder_id,
                        source_note.rel_dir,
                        target_pdf_name,
                        pdf_rec.content_sha256,
                    ),
                    (
                        txt_rec.dest_file_id,
                        OutputKind.PLAIN_TEXT.value,
                        dest_folder_id,
                        source_note.rel_dir,
                        target_txt_name,
                        txt_rec.content_sha256,
                    ),
                ],
            )

            return PublishResult(
                action_taken="moved",
                dest_folder_id=dest_folder_id,
                dest_rel_dir=source_note.rel_dir,
                pdf_file_id=pdf_rec.dest_file_id,
                txt_file_id=txt_rec.dest_file_id,
                pdf_name=target_pdf_name,
                txt_name=target_txt_name,
                pdf_sha256=pdf_rec.content_sha256,
                txt_sha256=txt_rec.content_sha256,
                archived_collisions=archived,
            )
