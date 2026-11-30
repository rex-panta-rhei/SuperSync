"""Command-line interface for the Supernote Google Drive offline OCR pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.markup import escape
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from note_pipeline.config import load_config
from note_pipeline.drive_client import GoogleDriveClient, load_credentials
from note_pipeline.models import SyncProgressEvent
from note_pipeline.pipeline import NoteSyncPipeline, verify_destination_state
from note_pipeline.state import StateStore, open_state_store

logger = logging.getLogger(__name__)

app = typer.Typer(
    name="note-pipeline",
    help="Sync Supernote .note files from Google Drive, run local offline OCR, "
    "and publish searchable PDFs + plain text to a mirrored Google Drive folder.",
    no_args_is_help=True,
)
console = Console()


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    if console.is_terminal:
        logging.basicConfig(
            level=level,
            format="%(name)s: %(message)s",
            datefmt="[%H:%M:%S]",
            handlers=[
                RichHandler(
                    console=console,
                    show_path=False,
                    markup=False,
                )
            ],
            force=True,
        )
    else:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
            force=True,
        )


class _TerminalProgressTracker:
    """Rich terminal progress bar (with non-TTY log fallback) for NoteSyncPipeline.run()."""

    def __init__(self, target_console: Console) -> None:
        self._console = target_console
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            TextColumn("[dim]{task.fields[current]}[/dim]"),
            console=target_console,
            transient=True,
            disable=not target_console.is_terminal,
        )
        self._task_id: TaskID | None = None
        self._active_paths: list[str] = []

    def __enter__(self) -> _TerminalProgressTracker:
        self._progress.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._progress.stop()

    def _format_active(self, fallback: str = "") -> str:
        if not self._active_paths:
            return escape(fallback)
        head = self._active_paths[0]
        if len(self._active_paths) == 1:
            return escape(head)
        return escape(f"{head} (+{len(self._active_paths) - 1} more)")

    def handle(self, event: SyncProgressEvent) -> None:
        if event.stage == "scanning":
            if self._task_id is None:
                self._task_id = self._progress.add_task(
                    "Scanning Google Drive...",
                    total=None,
                    current="",
                )
            return

        if self._task_id is None:
            self._task_id = self._progress.add_task(
                "Processing notes",
                total=event.total or None,
                current="",
            )

        if event.stage == "planned":
            if event.total > 0:
                self._progress.update(
                    self._task_id,
                    description="Processing notes",
                    total=event.total,
                    completed=0,
                    current="",
                )
            else:
                self._progress.update(
                    self._task_id,
                    description="Up to date",
                    total=1,
                    completed=1,
                    current=escape(event.detail),
                )
        elif event.stage == "file_start":
            if event.path and event.path not in self._active_paths:
                self._active_paths.append(event.path)
            self._progress.update(
                self._task_id,
                completed=event.completed,
                current=self._format_active(),
            )
        elif event.stage == "file_done":
            if event.path in self._active_paths:
                self._active_paths.remove(event.path)
            status_label = f"{event.status}: {event.path}" if event.status else event.path
            self._progress.update(
                self._task_id,
                completed=event.completed,
                current=self._format_active(fallback=status_label),
            )
            if not self._console.is_terminal:
                logger.info(
                    "[%d/%d] %s %s (%s)",
                    event.completed,
                    event.total,
                    event.status,
                    event.path,
                    event.detail,
                )
        elif event.stage == "state_sync":
            self._progress.update(
                self._task_id,
                description="Syncing .state.db...",
                current="",
            )
        elif event.stage == "done":
            if event.total > 0:
                self._progress.update(
                    self._task_id,
                    completed=event.total,
                    current="",
                )


@app.command()
def auth(
    config_file: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to YAML configuration file."),
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Authenticate with Google Drive and verify access to source & destination folders."""
    _configure_logging(verbose)
    cfg = load_config(config_file)
    creds = load_credentials(cfg)
    drive = GoogleDriveClient(creds, include_shared_drives=cfg.include_shared_drives)

    src = drive.get_item(cfg.source_folder_id)
    if src is None or src.trashed or not src.is_folder:
        console.print(f"[red]Source folder not accessible:[/red] {cfg.source_folder_id}")
        raise typer.Exit(code=1)

    dst = drive.get_item(cfg.destination_folder_id)
    if dst is None or dst.trashed or not dst.is_folder:
        console.print(f"[red]Destination folder not accessible:[/red] {cfg.destination_folder_id}")
        raise typer.Exit(code=1)

    console.print(f"[green]Authenticated successfully ({cfg.auth_mode}).[/green]")
    console.print(f"  Source folder:      {src.name} ({src.file_id})")
    console.print(f"  Destination folder: {dst.name} ({dst.file_id})")
    if cfg.ocr_backend == "ollama":
        from note_pipeline.ocr import check_ollama_ready

        ok, msg = check_ollama_ready(cfg.ollama_base_url, cfg.ollama_model)
        color = "green" if ok else "yellow"
        console.print(f"  Ollama OCR backend: [{color}]{msg}[/{color}]")


@app.command()
def sync(
    config_file: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to YAML configuration file."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="Plan actions without downloading, running OCR, or uploading."
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Force re-rendering and re-OCR for all source .note files."),
    ] = False,
    workers: Annotated[
        int | None,
        typer.Option("--workers", "-w", min=1, max=16, help="Override max concurrent workers."),
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Run incremental recursive sync from source Drive through offline OCR to destination Drive."""
    _configure_logging(verbose)
    cfg = load_config(config_file, overrides={"max_workers": workers})
    if not dry_run and cfg.ocr_backend == "ollama":
        from note_pipeline.ocr import check_ollama_ready

        ok, msg = check_ollama_ready(cfg.ollama_base_url, cfg.ollama_model)
        if not ok:
            logger.warning(
                "%s (RTR notes will still process; non-RTR notes will fail and retry next run)",
                msg,
            )

    creds = load_credentials(cfg)
    drive = GoogleDriveClient(creds, include_shared_drives=cfg.include_shared_drives)

    with open_state_store(cfg, drive) as state, _TerminalProgressTracker(console) as tracker:
        pipeline = NoteSyncPipeline(config=cfg, drive=drive, state=state)
        summary = pipeline.run(
            dry_run=dry_run,
            force=force,
            on_progress=tracker.handle,
        )

    table = Table(title="Sync Summary" + (" (DRY RUN)" if dry_run else ""))
    table.add_column("File", overflow="fold")
    table.add_column("Action")
    table.add_column("Status")
    table.add_column("Details", overflow="fold")

    for outcome in summary.outcomes:
        detail = outcome.detail
        if outcome.archived_collisions:
            detail = f"{detail} | archived: {', '.join(outcome.archived_collisions)}"
        table.add_row(outcome.path, outcome.action.value, outcome.status, detail)

    console.print(table)
    console.print(
        f"Scanned={summary.scanned} New={summary.processed} Recreated={summary.recreated} "
        f"Moved={summary.moved} ArchivedCollisions={summary.archived_collisions} "
        f"OrphanedPreserved={summary.orphaned} Skipped={summary.skipped} "
        f"Conflicts={summary.conflicts} Failed={summary.failed}"
    )

    if summary.failed > 0:
        raise typer.Exit(code=2)


@app.command()
def status(
    config_file: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to YAML configuration file."),
    ] = None,
) -> None:
    """Display tracked source files, preserved orphaned files, conflicts, and last sync stats."""
    cfg = load_config(config_file)
    with StateStore(cfg.resolved_state_db_path()) as state:
        records = state.list_drive_files()
        last_run = state.get_last_sync_run()

    table = Table(title=f"Tracked Files ({len(records)})")
    table.add_column("Path", overflow="fold")
    table.add_column("Status")
    table.add_column("Last Synced")
    table.add_column("Error / Note", overflow="fold")

    for rec in records:
        rel = f"{rec.rel_dir}/{rec.source_name}" if rec.rel_dir else rec.source_name
        table.add_row(rel, rec.status, rec.last_synced_at, rec.last_error or "")

    console.print(table)
    if last_run:
        console.print(
            f"Last run {last_run['run_id']} (dry_run={bool(last_run['dry_run'])}): "
            f"scanned={last_run['scanned']} processed={last_run['processed']} "
            f"recreated={last_run['recreated']} "
            f"archived_collisions={last_run['archived_collisions']} "
            f"failed={last_run['failed']}"
        )


@app.command()
def verify(
    config_file: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to YAML configuration file."),
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Verify tracked destination outputs in SQLite still exist in destination Google Drive."""
    _configure_logging(verbose)
    cfg = load_config(config_file)
    creds = load_credentials(cfg)
    drive = GoogleDriveClient(creds, include_shared_drives=cfg.include_shared_drives)

    with open_state_store(cfg, drive) as state:
        report = verify_destination_state(drive, state)

    console.print(f"[green]OK:[/green] {len(report['ok'])}")
    console.print(f"[yellow]Name drift:[/yellow] {len(report['name_drift'])}")
    for entry in report["name_drift"]:
        console.print(f"  - {entry}")
    console.print(f"[red]Missing in Drive:[/red] {len(report['missing_in_drive'])}")
    for entry in report["missing_in_drive"]:
        console.print(f"  - {entry}")

    if report["missing_in_drive"]:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
