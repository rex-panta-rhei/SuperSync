"""Google Drive API v3 client, auth helpers, and DriveBackend protocol."""

from __future__ import annotations

import hashlib
import logging
import os
import random
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, TypeVar

from google.auth.transport.requests import Request
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

from note_pipeline.config import PipelineConfig
from note_pipeline.models import DriveItem

logger = logging.getLogger(__name__)

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]
FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"
ITEM_FIELDS = (
    "id, name, mimeType, parents, md5Checksum, modifiedTime, size, "
    "trashed, appProperties, shortcutDetails(targetId, targetMimeType)"
)

T = TypeVar("T")


class DriveBackend(Protocol):
    """Protocol implemented by GoogleDriveClient and in-memory test doubles."""

    def get_item(self, file_id: str) -> DriveItem | None: ...

    def list_children(self, folder_id: str) -> list[DriveItem]: ...

    def find_children_by_name(
        self,
        folder_id: str,
        name: str,
        *,
        mime_type: str | None = None,
    ) -> list[DriveItem]: ...

    def create_folder(
        self,
        parent_id: str,
        name: str,
        *,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem: ...

    def download_file(
        self,
        file_id: str,
        dest_path: Path,
        *,
        expected_md5: str | None = None,
    ) -> str: ...

    def upload_file(
        self,
        parent_id: str,
        name: str,
        local_path: Path,
        *,
        mime_type: str,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem: ...

    def update_file_content(
        self,
        file_id: str,
        local_path: Path,
        *,
        mime_type: str,
        name: str | None = None,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem: ...

    def update_file_metadata(
        self,
        file_id: str,
        *,
        name: str | None = None,
        add_parents: list[str] | None = None,
        remove_parents: list[str] | None = None,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem: ...

    def trash_file(self, file_id: str) -> None: ...


def _escape_query_literal(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _parse_drive_item(raw: dict[str, Any]) -> DriveItem:
    shortcut = raw.get("shortcutDetails") or {}
    size_raw = raw.get("size")
    size_bytes = int(size_raw) if size_raw is not None else None
    return DriveItem(
        file_id=str(raw["id"]),
        name=str(raw["name"]),
        mime_type=str(raw["mimeType"]),
        parents=tuple(raw.get("parents") or ()),
        md5_checksum=raw.get("md5Checksum"),
        modified_time=str(raw.get("modifiedTime") or ""),
        size_bytes=size_bytes,
        trashed=bool(raw.get("trashed", False)),
        app_properties=dict(raw.get("appProperties") or {}),
        shortcut_target_id=shortcut.get("targetId"),
        shortcut_target_mime_type=shortcut.get("targetMimeType"),
    )


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, HttpError):
        status = getattr(exc.resp, "status", None)
        return status in {429, 500, 502, 503, 504}
    return isinstance(exc, (TimeoutError, ConnectionError))


def retry_drive_call(
    func: Callable[[], T],
    *,
    max_attempts: int = 5,
    base_delay: float = 0.5,
) -> T:
    """Execute a Drive API call with exponential backoff + jitter on transient failures."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return func()
        except Exception as exc:
            if attempt >= max_attempts or not _is_retryable_error(exc):
                raise
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0.0, 0.25)
            logger.warning(
                "Transient Drive API error (attempt %d/%d): %s; retrying in %.2fs",
                attempt,
                max_attempts,
                exc,
                delay,
            )
            time.sleep(delay)


def authenticate_oauth(credentials_path: Path, token_path: Path) -> Credentials:
    """Load or interactively obtain OAuth 2.0 credentials and persist token with 0600 mode."""
    creds: Credentials | None = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), DRIVE_SCOPES)

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    else:
        if not credentials_path.exists():
            raise FileNotFoundError(
                f"OAuth client credentials file not found at {credentials_path}. "
                "Download desktop OAuth credentials from Google Cloud Console."
            )
        flow = InstalledAppFlow.from_client_secrets_file(str(credentials_path), DRIVE_SCOPES)
        creds = flow.run_local_server(port=0)

    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")
    os.chmod(token_path, 0o600)
    return creds


def load_credentials(config: PipelineConfig) -> Any:
    """Load Google Drive credentials based on auth_mode."""
    if config.auth_mode == "service_account":
        if not config.credentials_path.exists():
            raise FileNotFoundError(f"Service account JSON not found at {config.credentials_path}")
        return service_account.Credentials.from_service_account_file(
            str(config.credentials_path),
            scopes=DRIVE_SCOPES,
        )
    return authenticate_oauth(config.credentials_path, config.token_path)


class GoogleDriveClient:
    """Thread-safe Google Drive API v3 client using per-thread service instances."""

    def __init__(
        self,
        credentials: Any,
        *,
        include_shared_drives: bool = True,
    ) -> None:
        self._credentials = credentials
        self._include_shared_drives = include_shared_drives
        self._cred_lock = threading.Lock()
        self._local = threading.local()

    def _service(self) -> Any:
        with self._cred_lock:
            if getattr(self._credentials, "expired", False) and getattr(
                self._credentials, "refresh_token", None
            ):
                self._credentials.refresh(Request())
        svc = getattr(self._local, "service", None)
        if svc is None:
            svc = build("drive", "v3", credentials=self._credentials, cache_discovery=False)
            self._local.service = svc
        return svc

    def _drive_kwargs(self) -> dict[str, Any]:
        if self._include_shared_drives:
            return {"supportsAllDrives": True}
        return {}

    def _list_kwargs(self) -> dict[str, Any]:
        if self._include_shared_drives:
            return {"supportsAllDrives": True, "includeItemsFromAllDrives": True}
        return {}

    def get_item(self, file_id: str) -> DriveItem | None:
        def _call() -> DriveItem | None:
            try:
                raw = (
                    self._service()
                    .files()
                    .get(fileId=file_id, fields=ITEM_FIELDS, **self._drive_kwargs())
                    .execute()
                )
            except HttpError as exc:
                if getattr(exc.resp, "status", None) == 404:
                    return None
                raise
            return _parse_drive_item(raw)

        return retry_drive_call(_call)

    def list_children(self, folder_id: str) -> list[DriveItem]:
        query = f"'{_escape_query_literal(folder_id)}' in parents and trashed = false"
        return self._paginated_list(query)

    def find_children_by_name(
        self,
        folder_id: str,
        name: str,
        *,
        mime_type: str | None = None,
    ) -> list[DriveItem]:
        parts = [
            f"'{_escape_query_literal(folder_id)}' in parents",
            f"name = '{_escape_query_literal(name)}'",
            "trashed = false",
        ]
        if mime_type is not None:
            parts.append(f"mimeType = '{_escape_query_literal(mime_type)}'")
        return self._paginated_list(" and ".join(parts))

    def _paginated_list(self, query: str) -> list[DriveItem]:
        items: list[DriveItem] = []
        page_token: str | None = None
        while True:

            def _call(token: str | None = page_token) -> dict[str, Any]:
                return (
                    self._service()
                    .files()
                    .list(
                        q=query,
                        pageSize=1000,
                        pageToken=token,
                        fields=f"nextPageToken, files({ITEM_FIELDS})",
                        **self._list_kwargs(),
                    )
                    .execute()
                )

            response = retry_drive_call(_call)
            for raw in response.get("files", []):
                items.append(_parse_drive_item(raw))
            page_token = response.get("nextPageToken")
            if not page_token:
                break
        return items

    def create_folder(
        self,
        parent_id: str,
        name: str,
        *,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem:
        body: dict[str, Any] = {
            "name": name,
            "mimeType": FOLDER_MIME_TYPE,
            "parents": [parent_id],
        }
        if app_properties:
            body["appProperties"] = app_properties

        def _call() -> DriveItem:
            raw = (
                self._service()
                .files()
                .create(body=body, fields=ITEM_FIELDS, **self._drive_kwargs())
                .execute()
            )
            return _parse_drive_item(raw)

        return retry_drive_call(_call)

    def download_file(
        self,
        file_id: str,
        dest_path: Path,
        *,
        expected_md5: str | None = None,
    ) -> str:
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        def _call() -> str:
            request = (
                self._service()
                .files()
                .get_media(
                    fileId=file_id,
                    **self._drive_kwargs(),
                )
            )
            md5_hash = hashlib.md5()
            with dest_path.open("wb") as fh:
                downloader = MediaIoBaseDownload(fh, request, chunksize=4 * 1024 * 1024)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
            with dest_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    md5_hash.update(chunk)
            actual_md5 = md5_hash.hexdigest()
            if expected_md5 and actual_md5.lower() != expected_md5.lower():
                raise ValueError(
                    f"MD5 mismatch for Drive file {file_id}: "
                    f"expected {expected_md5}, got {actual_md5}"
                )
            return actual_md5

        return retry_drive_call(_call)

    def upload_file(
        self,
        parent_id: str,
        name: str,
        local_path: Path,
        *,
        mime_type: str,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem:
        body: dict[str, Any] = {"name": name, "parents": [parent_id]}
        if app_properties:
            body["appProperties"] = app_properties

        def _call() -> DriveItem:
            media = MediaFileUpload(str(local_path), mimetype=mime_type, resumable=True)
            raw = (
                self._service()
                .files()
                .create(
                    body=body,
                    media_body=media,
                    fields=ITEM_FIELDS,
                    **self._drive_kwargs(),
                )
                .execute()
            )
            return _parse_drive_item(raw)

        return retry_drive_call(_call)

    def update_file_content(
        self,
        file_id: str,
        local_path: Path,
        *,
        mime_type: str,
        name: str | None = None,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem:
        body: dict[str, Any] = {}
        if name is not None:
            body["name"] = name
        if app_properties:
            body["appProperties"] = app_properties

        def _call() -> DriveItem:
            media = MediaFileUpload(str(local_path), mimetype=mime_type, resumable=True)
            raw = (
                self._service()
                .files()
                .update(
                    fileId=file_id,
                    body=body,
                    media_body=media,
                    fields=ITEM_FIELDS,
                    **self._drive_kwargs(),
                )
                .execute()
            )
            return _parse_drive_item(raw)

        return retry_drive_call(_call)

    def update_file_metadata(
        self,
        file_id: str,
        *,
        name: str | None = None,
        add_parents: list[str] | None = None,
        remove_parents: list[str] | None = None,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem:
        body: dict[str, Any] = {}
        if name is not None:
            body["name"] = name
        if app_properties:
            body["appProperties"] = app_properties

        kwargs: dict[str, Any] = {
            "fileId": file_id,
            "body": body,
            "fields": ITEM_FIELDS,
            **self._drive_kwargs(),
        }
        if add_parents:
            kwargs["addParents"] = ",".join(add_parents)
        if remove_parents:
            kwargs["removeParents"] = ",".join(remove_parents)

        def _call() -> DriveItem:
            raw = self._service().files().update(**kwargs).execute()
            return _parse_drive_item(raw)

        return retry_drive_call(_call)

    def trash_file(self, file_id: str) -> None:
        def _call() -> None:
            self._service().files().update(
                fileId=file_id,
                body={"trashed": True},
                fields="id",
                **self._drive_kwargs(),
            ).execute()

        retry_drive_call(_call)
