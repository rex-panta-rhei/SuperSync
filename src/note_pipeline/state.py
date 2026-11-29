"""Thread-safe SQLite provenance and state store for the sync pipeline."""

from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
import tempfile
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from note_pipeline.models import (
    DriveFileRecord,
    DriveFileStatus,
    DriveItem,
    ManagedOutputRecord,
    RunSummary,
)

if TYPE_CHECKING:
    from note_pipeline.config import PipelineConfig
    from note_pipeline.drive_client import DriveBackend

logger = logging.getLogger(__name__)

REMOTE_STATE_DB_NAME = ".state.db"
STATE_DB_MIME_TYPE = "application/x-sqlite3"
STATE_DB_APP_PROPERTIES: dict[str, str] = {
    "managed_by": "note_ocr_pipeline",
    "output_kind": "state_db",
}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS drive_files (
    source_file_id     TEXT PRIMARY KEY,
    rel_dir            TEXT NOT NULL,
    stem               TEXT NOT NULL,
    source_name        TEXT NOT NULL,
    source_md5         TEXT NOT NULL,
    source_modified    TEXT NOT NULL,
    pipeline_signature TEXT NOT NULL,
    status             TEXT NOT NULL,
    last_synced_at     TEXT NOT NULL,
    last_error         TEXT
);

CREATE TABLE IF NOT EXISTS managed_outputs (
    dest_file_id       TEXT PRIMARY KEY,
    source_file_id     TEXT NOT NULL REFERENCES drive_files(source_file_id),
    output_kind        TEXT NOT NULL,
    dest_folder_id     TEXT NOT NULL,
    dest_rel_dir       TEXT NOT NULL,
    dest_name          TEXT NOT NULL,
    is_archived        INTEGER NOT NULL DEFAULT 0,
    content_sha256     TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_managed_outputs_source
    ON managed_outputs(source_file_id, is_archived);

CREATE INDEX IF NOT EXISTS idx_managed_outputs_folder_name
    ON managed_outputs(dest_folder_id, dest_name);

CREATE TABLE IF NOT EXISTS dest_folders (
    rel_dir            TEXT PRIMARY KEY,
    dest_folder_id     TEXT NOT NULL,
    verified_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_runs (
    run_id              TEXT PRIMARY KEY,
    started_at          TEXT NOT NULL,
    finished_at         TEXT,
    dry_run             INTEGER NOT NULL,
    scanned             INTEGER DEFAULT 0,
    processed           INTEGER DEFAULT 0,
    recreated           INTEGER DEFAULT 0,
    moved               INTEGER DEFAULT 0,
    archived_collisions INTEGER DEFAULT 0,
    orphaned            INTEGER DEFAULT 0,
    skipped             INTEGER DEFAULT 0,
    conflicts           INTEGER DEFAULT 0,
    failed              INTEGER DEFAULT 0
);
"""


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class StateStore:
    """Persistent SQLite database tracking source files, destination outputs, and runs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def _row_to_drive_file(row: sqlite3.Row) -> DriveFileRecord:
        return DriveFileRecord(
            source_file_id=row["source_file_id"],
            rel_dir=row["rel_dir"],
            stem=row["stem"],
            source_name=row["source_name"],
            source_md5=row["source_md5"],
            source_modified=row["source_modified"],
            pipeline_signature=row["pipeline_signature"],
            status=row["status"],
            last_synced_at=row["last_synced_at"],
            last_error=row["last_error"],
        )

    @staticmethod
    def _row_to_managed_output(row: sqlite3.Row) -> ManagedOutputRecord:
        return ManagedOutputRecord(
            dest_file_id=row["dest_file_id"],
            source_file_id=row["source_file_id"],
            output_kind=row["output_kind"],
            dest_folder_id=row["dest_folder_id"],
            dest_rel_dir=row["dest_rel_dir"],
            dest_name=row["dest_name"],
            is_archived=bool(row["is_archived"]),
            content_sha256=row["content_sha256"],
            updated_at=row["updated_at"],
        )

    def get_drive_file(self, source_file_id: str) -> DriveFileRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM drive_files WHERE source_file_id = ?",
                (source_file_id,),
            ).fetchone()
            return self._row_to_drive_file(row) if row else None

    def list_drive_files(self, status: str | None = None) -> list[DriveFileRecord]:
        with self._lock:
            if status is None:
                rows = self._conn.execute(
                    "SELECT * FROM drive_files ORDER BY rel_dir, stem"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM drive_files WHERE status = ? ORDER BY rel_dir, stem",
                    (status,),
                ).fetchall()
            return [self._row_to_drive_file(r) for r in rows]

    def upsert_drive_file(
        self,
        *,
        source_file_id: str,
        rel_dir: str,
        stem: str,
        source_name: str,
        source_md5: str,
        source_modified: str,
        pipeline_signature: str,
        status: str,
        last_error: str | None = None,
    ) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO drive_files (
                    source_file_id, rel_dir, stem, source_name, source_md5,
                    source_modified, pipeline_signature, status, last_synced_at, last_error
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_file_id) DO UPDATE SET
                    rel_dir = excluded.rel_dir,
                    stem = excluded.stem,
                    source_name = excluded.source_name,
                    source_md5 = excluded.source_md5,
                    source_modified = excluded.source_modified,
                    pipeline_signature = excluded.pipeline_signature,
                    status = excluded.status,
                    last_synced_at = excluded.last_synced_at,
                    last_error = excluded.last_error
                """,
                (
                    source_file_id,
                    rel_dir,
                    stem,
                    source_name,
                    source_md5,
                    source_modified,
                    pipeline_signature,
                    status,
                    now,
                    last_error,
                ),
            )
            self._conn.commit()

    def mark_source_deleted(self, source_file_id: str) -> None:
        """Mark a source file as deleted without deleting any managed destination records."""
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                UPDATE drive_files
                SET status = ?, last_synced_at = ?, last_error = NULL
                WHERE source_file_id = ?
                """,
                (DriveFileStatus.ORPHANED_SOURCE_DELETED.value, now, source_file_id),
            )
            self._conn.commit()

    def upsert_managed_output(
        self,
        *,
        dest_file_id: str,
        source_file_id: str,
        output_kind: str,
        dest_folder_id: str,
        dest_rel_dir: str,
        dest_name: str,
        content_sha256: str,
        is_archived: bool = False,
    ) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO managed_outputs (
                    dest_file_id, source_file_id, output_kind, dest_folder_id,
                    dest_rel_dir, dest_name, is_archived, content_sha256, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dest_file_id) DO UPDATE SET
                    source_file_id = excluded.source_file_id,
                    output_kind = excluded.output_kind,
                    dest_folder_id = excluded.dest_folder_id,
                    dest_rel_dir = excluded.dest_rel_dir,
                    dest_name = excluded.dest_name,
                    is_archived = excluded.is_archived,
                    content_sha256 = excluded.content_sha256,
                    updated_at = excluded.updated_at
                """,
                (
                    dest_file_id,
                    source_file_id,
                    output_kind,
                    dest_folder_id,
                    dest_rel_dir,
                    dest_name,
                    1 if is_archived else 0,
                    content_sha256,
                    now,
                ),
            )
            self._conn.commit()

    def record_successful_publish(
        self,
        *,
        source_file_id: str,
        rel_dir: str,
        stem: str,
        source_name: str,
        source_md5: str,
        source_modified: str,
        pipeline_signature: str,
        outputs: list[tuple[str, str, str, str, str, str]],
        replaced_dest_ids: list[str] | None = None,
    ) -> None:
        """Atomically persist active drive_file + its destination outputs.

        Each tuple in `outputs` is:
            (dest_file_id, output_kind, dest_folder_id, dest_rel_dir, dest_name, content_sha256)
        """
        now = utc_now_iso()
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO drive_files (
                        source_file_id, rel_dir, stem, source_name, source_md5,
                        source_modified, pipeline_signature, status, last_synced_at, last_error
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                    ON CONFLICT(source_file_id) DO UPDATE SET
                        rel_dir = excluded.rel_dir,
                        stem = excluded.stem,
                        source_name = excluded.source_name,
                        source_md5 = excluded.source_md5,
                        source_modified = excluded.source_modified,
                        pipeline_signature = excluded.pipeline_signature,
                        status = excluded.status,
                        last_synced_at = excluded.last_synced_at,
                        last_error = NULL
                    """,
                    (
                        source_file_id,
                        rel_dir,
                        stem,
                        source_name,
                        source_md5,
                        source_modified,
                        pipeline_signature,
                        DriveFileStatus.ACTIVE.value,
                        now,
                    ),
                )
                if replaced_dest_ids:
                    placeholders = ",".join("?" for _ in replaced_dest_ids)
                    self._conn.execute(
                        f"DELETE FROM managed_outputs WHERE dest_file_id IN ({placeholders})",
                        replaced_dest_ids,
                    )
                for (
                    dest_file_id,
                    output_kind,
                    dest_folder_id,
                    dest_rel_dir,
                    dest_name,
                    content_sha256,
                ) in outputs:
                    self._conn.execute(
                        """
                        INSERT INTO managed_outputs (
                            dest_file_id, source_file_id, output_kind, dest_folder_id,
                            dest_rel_dir, dest_name, is_archived, content_sha256, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                        ON CONFLICT(dest_file_id) DO UPDATE SET
                            source_file_id = excluded.source_file_id,
                            output_kind = excluded.output_kind,
                            dest_folder_id = excluded.dest_folder_id,
                            dest_rel_dir = excluded.dest_rel_dir,
                            dest_name = excluded.dest_name,
                            is_archived = 0,
                            content_sha256 = excluded.content_sha256,
                            updated_at = excluded.updated_at
                        """,
                        (
                            dest_file_id,
                            source_file_id,
                            output_kind,
                            dest_folder_id,
                            dest_rel_dir,
                            dest_name,
                            content_sha256,
                            now,
                        ),
                    )

    def mark_outputs_archived(
        self,
        renamed_outputs: dict[str, str],
        archived_source_ids: set[str],
    ) -> None:
        """Update managed_outputs and drive_files after date-postfix archiving."""
        now = utc_now_iso()
        with self._lock:
            with self._conn:
                for dest_file_id, new_name in renamed_outputs.items():
                    self._conn.execute(
                        """
                        UPDATE managed_outputs
                        SET dest_name = ?, is_archived = 1, updated_at = ?
                        WHERE dest_file_id = ?
                        """,
                        (new_name, now, dest_file_id),
                    )
                for source_file_id in archived_source_ids:
                    self._conn.execute(
                        """
                        UPDATE drive_files
                        SET status = ?, last_synced_at = ?
                        WHERE source_file_id = ?
                        """,
                        (DriveFileStatus.ARCHIVED.value, now, source_file_id),
                    )

    def get_managed_outputs_for_source(
        self,
        source_file_id: str,
        *,
        include_archived: bool = False,
    ) -> list[ManagedOutputRecord]:
        with self._lock:
            if include_archived:
                rows = self._conn.execute(
                    "SELECT * FROM managed_outputs WHERE source_file_id = ?",
                    (source_file_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM managed_outputs
                    WHERE source_file_id = ? AND is_archived = 0
                    """,
                    (source_file_id,),
                ).fetchall()
            return [self._row_to_managed_output(r) for r in rows]

    def get_managed_output_by_dest_id(self, dest_file_id: str) -> ManagedOutputRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM managed_outputs WHERE dest_file_id = ?",
                (dest_file_id,),
            ).fetchone()
            return self._row_to_managed_output(row) if row else None

    def list_managed_outputs(self, *, include_archived: bool = True) -> list[ManagedOutputRecord]:
        with self._lock:
            if include_archived:
                rows = self._conn.execute(
                    "SELECT * FROM managed_outputs ORDER BY dest_rel_dir, dest_name"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM managed_outputs
                    WHERE is_archived = 0
                    ORDER BY dest_rel_dir, dest_name
                    """
                ).fetchall()
            return [self._row_to_managed_output(r) for r in rows]

    def get_cached_dest_folder(self, rel_dir: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT dest_folder_id FROM dest_folders WHERE rel_dir = ?",
                (rel_dir,),
            ).fetchone()
            return str(row["dest_folder_id"]) if row else None

    def set_cached_dest_folder(self, rel_dir: str, dest_folder_id: str) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO dest_folders (rel_dir, dest_folder_id, verified_at)
                VALUES (?, ?, ?)
                ON CONFLICT(rel_dir) DO UPDATE SET
                    dest_folder_id = excluded.dest_folder_id,
                    verified_at = excluded.verified_at
                """,
                (rel_dir, dest_folder_id, now),
            )
            self._conn.commit()

    def invalidate_dest_folder(self, rel_dir: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM dest_folders WHERE rel_dir = ?", (rel_dir,))
            self._conn.commit()

    def start_sync_run(self, *, dry_run: bool) -> str:
        run_id = uuid.uuid4().hex[:12]
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT INTO sync_runs (run_id, started_at, dry_run) VALUES (?, ?, ?)",
                (run_id, now, 1 if dry_run else 0),
            )
            self._conn.commit()
        return run_id

    def finish_sync_run(self, summary: RunSummary) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                UPDATE sync_runs SET
                    finished_at = ?,
                    scanned = ?,
                    processed = ?,
                    recreated = ?,
                    moved = ?,
                    archived_collisions = ?,
                    orphaned = ?,
                    skipped = ?,
                    conflicts = ?,
                    failed = ?
                WHERE run_id = ?
                """,
                (
                    now,
                    summary.scanned,
                    summary.processed,
                    summary.recreated,
                    summary.moved,
                    summary.archived_collisions,
                    summary.orphaned,
                    summary.skipped,
                    summary.conflicts,
                    summary.failed,
                    summary.run_id,
                ),
            )
            self._conn.commit()

    def get_last_sync_run(self) -> dict[str, object] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sync_runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row else None

    def export_snapshot(self, dest_path: Path) -> Path:
        """Write a self-contained, WAL-free SQLite snapshot using sqlite3 backup()."""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        for suffix in ("", "-wal", "-shm"):
            Path(f"{dest_path}{suffix}").unlink(missing_ok=True)

        with self._lock:
            self._conn.commit()
            dst_conn = sqlite3.connect(str(dest_path))
            try:
                self._conn.backup(dst_conn)
                dst_conn.execute("PRAGMA journal_mode=DELETE;")
                dst_conn.commit()
            finally:
                dst_conn.close()
        return dest_path


def _parse_iso_timestamp(value: str) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_state_mtime(local_db_path: Path) -> float:
    mtime = local_db_path.stat().st_mtime
    wal_path = Path(f"{local_db_path}-wal")
    if wal_path.exists():
        mtime = max(mtime, wal_path.stat().st_mtime)
    return mtime


def _validate_sqlite_file(path: Path) -> bool:
    """Verify a downloaded file is a readable SQLite 3 database."""
    try:
        if not path.exists() or path.stat().st_size < 100:
            return False
        with path.open("rb") as fh:
            if fh.read(16) != b"SQLite format 3\x00":
                return False
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            conn.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()
        finally:
            conn.close()
        return True
    except Exception:
        return False


def find_remote_state_db(
    drive: DriveBackend,
    destination_folder_id: str,
) -> DriveItem | None:
    """Locate the remote .state.db file in the root of destination_folder_id, if present."""
    candidates = [
        item
        for item in drive.find_children_by_name(destination_folder_id, REMOTE_STATE_DB_NAME)
        if not item.trashed and not item.is_folder
    ]
    if not candidates:
        return None

    def _rank(item: DriveItem) -> tuple[int, str, str]:
        managed = 1 if item.app_properties.get("managed_by") == "note_ocr_pipeline" else 0
        return (managed, item.modified_time, item.file_id)

    candidates.sort(key=_rank, reverse=True)
    return candidates[0]


def pull_state_db_from_dest(
    drive: DriveBackend,
    destination_folder_id: str,
    local_db_path: Path,
) -> bool:
    """Bootstrap or refresh the local partitioned state.db from destination root .state.db.

    Pulls when:
      - local_db_path does not exist yet (e.g., fresh machine or new destination partition), OR
      - remote .state.db has a strictly newer modified_time than local_db_path and differs in MD5.

    Returns True if a remote copy was downloaded and installed locally.
    """
    remote = find_remote_state_db(drive, destination_folder_id)
    if remote is None:
        return False

    remote_dt = _parse_iso_timestamp(remote.modified_time)
    if local_db_path.exists():
        wal_exists = Path(f"{local_db_path}-wal").exists()
        if (
            not wal_exists
            and remote.md5_checksum
            and _file_md5(local_db_path) == remote.md5_checksum
        ):
            return False
        if remote_dt is None:
            return False
        local_dt = datetime.fromtimestamp(_local_state_mtime(local_db_path), tz=UTC)
        if remote_dt <= local_dt:
            return False

    local_db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_db_path.with_name(f".{local_db_path.name}.pull.{uuid.uuid4().hex[:8]}")
    try:
        drive.download_file(remote.file_id, tmp_path, expected_md5=remote.md5_checksum)
        if not _validate_sqlite_file(tmp_path):
            logger.warning(
                "Remote %s (%s) is not a valid SQLite database; ignoring remote copy",
                REMOTE_STATE_DB_NAME,
                remote.file_id,
            )
            tmp_path.unlink(missing_ok=True)
            return False

        for suffix in ("-wal", "-shm"):
            Path(f"{local_db_path}{suffix}").unlink(missing_ok=True)
        os.replace(tmp_path, local_db_path)
        if remote_dt is not None:
            ts = remote_dt.timestamp()
            os.utime(local_db_path, (ts, ts))
        logger.info(
            "Pulled remote %s (%s) into %s",
            REMOTE_STATE_DB_NAME,
            remote.file_id,
            local_db_path,
        )
        return True
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


_LOOKUP_REMOTE = object()


def push_state_db_to_dest(
    drive: DriveBackend,
    state: StateStore,
    destination_folder_id: str,
    *,
    existing_remote: DriveItem | None | object = _LOOKUP_REMOTE,
    temp_root: Path | None = None,
) -> DriveItem:
    """Export a clean WAL-free snapshot of state.db and upload/update .state.db in dest root."""
    temp_base = str(temp_root) if temp_root is not None else None
    if temp_root is not None:
        temp_root.mkdir(parents=True, exist_ok=True)

    remote_item: DriveItem | None
    if existing_remote is _LOOKUP_REMOTE:
        remote_item = find_remote_state_db(drive, destination_folder_id)
    else:
        assert existing_remote is None or isinstance(existing_remote, DriveItem)
        remote_item = existing_remote

    with tempfile.TemporaryDirectory(prefix="sn_state_", dir=temp_base) as tmp_str:
        snapshot_path = Path(tmp_str) / REMOTE_STATE_DB_NAME
        state.export_snapshot(snapshot_path)

        if remote_item is not None:
            uploaded = drive.update_file_content(
                remote_item.file_id,
                snapshot_path,
                mime_type=STATE_DB_MIME_TYPE,
                name=REMOTE_STATE_DB_NAME,
                app_properties=dict(STATE_DB_APP_PROPERTIES),
            )
        else:
            uploaded = drive.upload_file(
                destination_folder_id,
                REMOTE_STATE_DB_NAME,
                snapshot_path,
                mime_type=STATE_DB_MIME_TYPE,
                app_properties=dict(STATE_DB_APP_PROPERTIES),
            )

    # Guard against slight Drive server clock lead so the same host won't spuriously re-pull.
    remote_dt = _parse_iso_timestamp(uploaded.modified_time)
    if remote_dt is not None and state.db_path.exists():
        local_mtime = _local_state_mtime(state.db_path)
        if remote_dt.timestamp() > local_mtime:
            ts = remote_dt.timestamp()
            os.utime(state.db_path, (ts, ts))

    return uploaded


def open_state_store(
    config: PipelineConfig,
    drive: DriveBackend | None = None,
    *,
    pull_remote: bool = True,
) -> StateStore:
    """Resolve the destination-partitioned local state.db, optionally pulling from Drive first."""
    local_path = config.resolved_state_db_path()
    if pull_remote and config.sync_state_to_dest and drive is not None:
        pull_state_db_from_dest(drive, config.destination_folder_id, local_path)
    return StateStore(local_path)
