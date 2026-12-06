"""End-to-end orchestrator for syncing Supernote .note files through offline OCR to Google Drive."""

from __future__ import annotations

import logging
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from note_pipeline.config import PipelineConfig
from note_pipeline.dest_publisher import DestinationPublisher
from note_pipeline.drive_client import DriveBackend
from note_pipeline.models import (
    DriveFileStatus,
    FileOutcome,
    PlannedAction,
    RunSummary,
    SyncActionKind,
    SyncProgressEvent,
)
from note_pipeline.ocr import OcrEngine, OcrMyPdfEngine, OllamaVisionOcrEngine
from note_pipeline.render import NoteRenderer, SupernoteRenderer
from note_pipeline.source_sync import plan_sync_actions, scan_source_notes
from note_pipeline.state import (
    StateStore,
    find_remote_state_db,
    push_state_db_to_dest,
)

logger = logging.getLogger(__name__)


def _build_default_ocr_engine(config: PipelineConfig) -> OcrEngine:
    if config.ocr_backend == "ollama":
        return OllamaVisionOcrEngine(
            base_url=config.ollama_base_url,
            model=config.ollama_model,
            think=config.ollama_think,
            timeout_seconds=config.ollama_timeout_seconds,
            prompt=config.ollama_prompt,
        )
    return OcrMyPdfEngine(
        languages=config.ocr_languages,
        force_ocr=config.ocr_force,
        deskew=config.ocr_deskew,
        optimize=config.ocr_optimize,
        jobs=config.ocr_jobs,
        pagesegmode=config.ocr_pagesegmode,
        oversample=config.ocr_oversample,
    )


class NoteSyncPipeline:
    """Coordinates recursive Drive discovery, local rendering/OCR, and mirrored Drive publishing."""

    def __init__(
        self,
        *,
        config: PipelineConfig,
        drive: DriveBackend,
        state: StateStore,
        renderer: NoteRenderer | None = None,
        ocr_engine: OcrEngine | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.config = config
        self.drive = drive
        self.state = state
        self.renderer: NoteRenderer = renderer or SupernoteRenderer(
            vectorize=config.vectorize,
            enable_links=config.enable_links,
            use_embedded_recognition=config.use_embedded_recognition,
            strip_background_for_ocr=config.ocr_strip_background,
            render_fallback_images=(config.ocr_backend == "ollama"),
        )
        self.ocr_engine: OcrEngine = ocr_engine or _build_default_ocr_engine(config)
        self.publisher = DestinationPublisher(
            drive=drive,
            state=state,
            config=config,
            clock=clock,
        )

    def run(
        self,
        *,
        dry_run: bool = False,
        force: bool = False,
        on_progress: Callable[[SyncProgressEvent], None] | None = None,
    ) -> RunSummary:
        """Execute a full incremental sync run."""
        pipeline_sig = self.config.compute_pipeline_signature()
        run_id = self.state.start_sync_run(dry_run=dry_run)
        summary = RunSummary(run_id=run_id, dry_run=dry_run)
        progress_lock = threading.Lock()

        def _emit(event: SyncProgressEvent) -> None:
            if on_progress is not None:
                with progress_lock:
                    on_progress(event)

        _emit(SyncProgressEvent(stage="scanning"))
        source_notes = scan_source_notes(
            self.drive,
            self.config.source_folder_id,
            follow_shortcuts=self.config.follow_shortcuts,
        )
        summary.scanned = len(source_notes)

        actions = plan_sync_actions(
            source_notes,
            self.state,
            self.drive,
            pipeline_sig,
            force=force,
        )

        if dry_run:
            for action in actions:
                if action.kind == SyncActionKind.UNCHANGED:
                    summary.skipped += 1
                elif action.kind == SyncActionKind.SOURCE_DELETED:
                    summary.orphaned += 1
                elif action.kind == SyncActionKind.MOVED:
                    summary.moved += 1
                elif action.kind in {SyncActionKind.MODIFIED, SyncActionKind.MOVED_AND_MODIFIED}:
                    summary.recreated += 1
                elif action.kind == SyncActionKind.NEW:
                    summary.processed += 1
                summary.outcomes.append(
                    FileOutcome(
                        path=action.display_path,
                        action=action.kind,
                        status="dry_run",
                        detail=action.reason,
                    )
                )
            _emit(
                SyncProgressEvent(
                    stage="planned",
                    total=0,
                    completed=0,
                    detail=f"dry run: scanned {summary.scanned} notes",
                )
            )
            self.state.finish_sync_run(summary)
            _emit(SyncProgressEvent(stage="done", total=0, completed=0))
            return summary

        # 1. Record skipped and source-deleted files first (source deletions NEVER touch Drive!)
        process_actions: list[PlannedAction] = []
        move_actions: list[PlannedAction] = []

        for action in actions:
            if action.kind == SyncActionKind.UNCHANGED:
                summary.skipped += 1
                summary.outcomes.append(
                    FileOutcome(
                        path=action.display_path,
                        action=action.kind,
                        status="skipped",
                        detail=action.reason,
                    )
                )
            elif action.kind == SyncActionKind.SOURCE_DELETED:
                assert action.existing_record is not None
                self.state.mark_source_deleted(action.existing_record.source_file_id)
                summary.orphaned += 1
                summary.outcomes.append(
                    FileOutcome(
                        path=action.display_path,
                        action=action.kind,
                        status="orphaned",
                        detail="source deleted; destination .pdf/.txt preserved",
                    )
                )
            elif action.kind == SyncActionKind.MOVED:
                move_actions.append(action)
            else:
                process_actions.append(action)

        total_work = len(move_actions) + len(process_actions)
        completed_work = 0
        _emit(
            SyncProgressEvent(
                stage="planned",
                total=total_work,
                completed=0,
                detail=(
                    f"scanned={summary.scanned}, to_process={total_work}, skipped={summary.skipped}"
                ),
            )
        )

        # 2. Execute lightweight Drive-only moves before heavy render/OCR work
        for action in move_actions:
            _emit(
                SyncProgressEvent(
                    stage="file_start",
                    total=total_work,
                    completed=completed_work,
                    path=action.display_path,
                    action=action.kind,
                )
            )
            outcome = self._execute_move(action, pipeline_sig)
            self._tally_outcome(summary, outcome)
            completed_work += 1
            _emit(
                SyncProgressEvent(
                    stage="file_done",
                    total=total_work,
                    completed=completed_work,
                    path=outcome.path,
                    action=outcome.action,
                    status=outcome.status,
                    detail=outcome.detail,
                )
            )

        # 3. Execute download -> temp PDF -> offline OCR -> Drive upload with fault isolation
        def _run_process_with_progress(action: PlannedAction) -> FileOutcome:
            if on_progress is not None:
                with progress_lock:
                    on_progress(
                        SyncProgressEvent(
                            stage="file_start",
                            total=total_work,
                            completed=completed_work,
                            path=action.display_path,
                            action=action.kind,
                        )
                    )
            return self._execute_process(action, pipeline_sig)

        if self.config.max_workers <= 1 or len(process_actions) <= 1:
            for action in process_actions:
                outcome = _run_process_with_progress(action)
                self._tally_outcome(summary, outcome)
                completed_work += 1
                _emit(
                    SyncProgressEvent(
                        stage="file_done",
                        total=total_work,
                        completed=completed_work,
                        path=outcome.path,
                        action=outcome.action,
                        status=outcome.status,
                        detail=outcome.detail,
                    )
                )
        else:
            with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
                future_map = {
                    executor.submit(_run_process_with_progress, action): action
                    for action in process_actions
                }
                for future in as_completed(future_map):
                    outcome = future.result()
                    self._tally_outcome(summary, outcome)
                    with progress_lock:
                        completed_work += 1
                        if on_progress is not None:
                            on_progress(
                                SyncProgressEvent(
                                    stage="file_done",
                                    total=total_work,
                                    completed=completed_work,
                                    path=outcome.path,
                                    action=outcome.action,
                                    status=outcome.status,
                                    detail=outcome.detail,
                                )
                            )

        summary.outcomes.sort(key=lambda o: o.path)
        self.state.finish_sync_run(summary)

        if self.config.sync_state_to_dest:
            has_file_changes = (
                summary.processed
                + summary.recreated
                + summary.moved
                + summary.orphaned
                + summary.archived_collisions
                + summary.conflicts
                + summary.failed
            ) > 0
            existing_remote = find_remote_state_db(self.drive, self.config.destination_folder_id)
            if has_file_changes or existing_remote is None:
                _emit(
                    SyncProgressEvent(
                        stage="state_sync",
                        total=total_work,
                        completed=completed_work,
                    )
                )
                push_state_db_to_dest(
                    self.drive,
                    self.state,
                    self.config.destination_folder_id,
                    existing_remote=existing_remote,
                    temp_root=self.config.temp_root,
                )

        _emit(SyncProgressEvent(stage="done", total=total_work, completed=completed_work))
        return summary

    def _tally_outcome(self, summary: RunSummary, outcome: FileOutcome) -> None:
        summary.outcomes.append(outcome)
        summary.archived_collisions += len(outcome.archived_collisions)
        if outcome.status == "failed":
            summary.failed += 1
        elif outcome.status == "conflict":
            summary.conflicts += 1
        elif outcome.action == SyncActionKind.MOVED:
            summary.moved += 1
        elif outcome.action in {SyncActionKind.MODIFIED, SyncActionKind.MOVED_AND_MODIFIED}:
            summary.recreated += 1
        elif outcome.action == SyncActionKind.NEW:
            summary.processed += 1

    def _execute_move(self, action: PlannedAction, pipeline_sig: str) -> FileOutcome:
        assert action.source_note is not None
        assert action.existing_record is not None
        try:
            pub = self.publisher.move_outputs_without_reocr(
                source_note=action.source_note,
                existing_record=action.existing_record,
                pipeline_signature=pipeline_sig,
            )
            if pub.conflict_reason is not None:
                logger.warning("Conflict moving %s: %s", action.display_path, pub.conflict_reason)
                return FileOutcome(
                    path=action.display_path,
                    action=action.kind,
                    status="conflict",
                    detail=pub.conflict_reason,
                )
            return FileOutcome(
                path=action.display_path,
                action=action.kind,
                status="ok",
                detail=f"moved to {pub.dest_rel_dir or '/'}/{pub.pdf_name}",
                archived_collisions=pub.archived_collisions,
            )
        except Exception as exc:
            logger.exception("Failed moving outputs for %s", action.display_path)
            self.state.upsert_drive_file(
                source_file_id=action.source_note.file_id,
                rel_dir=action.existing_record.rel_dir,
                stem=action.existing_record.stem,
                source_name=action.existing_record.source_name,
                source_md5=action.existing_record.source_md5,
                source_modified=action.existing_record.source_modified,
                pipeline_signature=action.existing_record.pipeline_signature,
                status=DriveFileStatus.FAILED.value,
                last_error=str(exc),
            )
            return FileOutcome(
                path=action.display_path,
                action=action.kind,
                status="failed",
                detail=str(exc),
            )

    def _execute_process(self, action: PlannedAction, pipeline_sig: str) -> FileOutcome:
        assert action.source_note is not None
        note = action.source_note
        temp_base = str(self.config.temp_root) if self.config.temp_root is not None else None
        if self.config.temp_root is not None:
            self.config.temp_root.mkdir(parents=True, exist_ok=True)

        try:
            with tempfile.TemporaryDirectory(prefix="sn_ocr_", dir=temp_base) as tmp_str:
                tmp_dir = Path(tmp_str)
                local_note = tmp_dir / note.name
                temp_pdf = tmp_dir / "temp_render.pdf"
                final_pdf = tmp_dir / note.pdf_name
                final_txt = tmp_dir / note.txt_name

                # 1. Download .note from source Google Drive
                expected_md5 = None if note.md5_checksum.startswith("mtime:") else note.md5_checksum
                self.drive.download_file(note.file_id, local_note, expected_md5=expected_md5)

                # 2. Render Supernote .note -> temporary PDF (+ embedded RTR text when enabled)
                render_result = self.renderer.render_to_pdf(local_note, temp_pdf)

                # 3. Build searchable PDF + plain text .txt (embedded RTR overlay + OCR fallback)
                ocr_kwargs: dict[str, object] = {}
                if self.config.use_embedded_recognition and render_result.embedded_pages:
                    ocr_kwargs["embedded_pages"] = render_result.embedded_pages
                if self.config.ocr_strip_background and render_result.strokes_only_images:
                    ocr_kwargs["strokes_only_images"] = render_result.strokes_only_images
                if render_result.ocr_page_images:
                    ocr_kwargs["ocr_page_images"] = render_result.ocr_page_images

                ocr_result = self.ocr_engine.process(
                    render_result.temp_pdf_path,
                    final_pdf,
                    final_txt,
                    **ocr_kwargs,  # type: ignore[arg-type]
                )

                # 4. Upload/recreate outputs in mirrored destination Google Drive
                pub = self.publisher.publish_outputs(
                    source_note=note,
                    pdf_path=ocr_result.pdf_path,
                    txt_path=ocr_result.txt_path,
                    pipeline_signature=pipeline_sig,
                    existing_record=action.existing_record,
                )

                if pub.conflict_reason is not None:
                    logger.warning(
                        "Conflict publishing %s: %s", note.rel_note_path, pub.conflict_reason
                    )
                    return FileOutcome(
                        path=note.rel_note_path,
                        action=action.kind,
                        status="conflict",
                        detail=pub.conflict_reason,
                    )

                if ocr_result.embedded_text_pages > 0:
                    page_info = (
                        f"{ocr_result.page_count}p: "
                        f"{ocr_result.embedded_text_pages} embedded + "
                        f"{ocr_result.ocr_fallback_pages} ocr"
                    )
                else:
                    page_info = f"{ocr_result.page_count}p"
                detail = (
                    f"{pub.action_taken} {pub.pdf_name} + {pub.txt_name} "
                    f"({page_info}, {ocr_result.extracted_chars} chars)"
                )
                return FileOutcome(
                    path=note.rel_note_path,
                    action=action.kind,
                    status="ok",
                    detail=detail,
                    archived_collisions=pub.archived_collisions,
                )
        except Exception as exc:
            logger.exception("Failed processing %s", note.rel_note_path)
            self.state.upsert_drive_file(
                source_file_id=note.file_id,
                rel_dir=note.rel_dir,
                stem=note.stem,
                source_name=note.name,
                source_md5=note.md5_checksum,
                source_modified=note.modified_time,
                pipeline_signature=pipeline_sig,
                status=DriveFileStatus.FAILED.value,
                last_error=str(exc),
            )
            return FileOutcome(
                path=note.rel_note_path,
                action=action.kind,
                status="failed",
                detail=str(exc),
            )


def verify_destination_state(
    drive: DriveBackend,
    state: StateStore,
) -> dict[str, list[str]]:
    """Audit tracked managed outputs in SQLite against destination Google Drive."""
    report: dict[str, list[str]] = {
        "ok": [],
        "missing_in_drive": [],
        "name_drift": [],
    }
    for out in state.list_managed_outputs(include_archived=True):
        label = f"{out.dest_rel_dir}/{out.dest_name}" if out.dest_rel_dir else out.dest_name
        item = drive.get_item(out.dest_file_id)
        if item is None or item.trashed:
            report["missing_in_drive"].append(f"{label} (id={out.dest_file_id})")
        elif item.name != out.dest_name:
            report["name_drift"].append(
                f"{label} -> Drive has {item.name!r} (id={out.dest_file_id})"
            )
        else:
            report["ok"].append(label)
    return report
