"""Shared pytest fixtures: in-memory FakeDriveBackend and real image-PDF test helpers."""

from __future__ import annotations

import hashlib
import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from note_pipeline.config import PipelineConfig
from note_pipeline.drive_client import FOLDER_MIME_TYPE
from note_pipeline.models import DriveItem, RenderResult


class FakeDriveBackend:
    """Thread-safe in-memory Google Drive backend implementing DriveBackend for tests."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._seq = 0
        self.items: dict[str, DriveItem] = {}
        self.contents: dict[str, bytes] = {}
        self.download_calls: list[str] = []
        self.upload_calls: list[tuple[str, str]] = []
        self.update_content_calls: list[str] = []
        self.update_metadata_calls: list[tuple[str, str | None]] = []
        self.trash_calls: list[str] = []

    def _next_id(self, prefix: str = "id") -> str:
        self._seq += 1
        return f"{prefix}_{self._seq:04d}"

    def add_root_folder(self, folder_id: str, name: str) -> DriveItem:
        with self._lock:
            item = DriveItem(
                file_id=folder_id,
                name=name,
                mime_type=FOLDER_MIME_TYPE,
                parents=(),
                modified_time="2026-11-27T00:00:00Z",
            )
            self.items[folder_id] = item
            return item

    def seed_file(
        self,
        parent_id: str,
        name: str,
        content: bytes,
        *,
        mime_type: str = "application/octet-stream",
        file_id: str | None = None,
        app_properties: dict[str, str] | None = None,
        modified_time: str = "2026-11-27T12:00:00Z",
    ) -> DriveItem:
        with self._lock:
            fid = file_id or self._next_id("file")
            md5 = hashlib.md5(content).hexdigest()
            item = DriveItem(
                file_id=fid,
                name=name,
                mime_type=mime_type,
                parents=(parent_id,),
                md5_checksum=md5,
                modified_time=modified_time,
                size_bytes=len(content),
                trashed=False,
                app_properties=dict(app_properties or {}),
            )
            self.items[fid] = item
            self.contents[fid] = content
            return item

    def seed_shortcut(
        self,
        parent_id: str,
        name: str,
        target_id: str,
        target_mime_type: str,
        *,
        file_id: str | None = None,
    ) -> DriveItem:
        with self._lock:
            fid = file_id or self._next_id("sc")
            item = DriveItem(
                file_id=fid,
                name=name,
                mime_type="application/vnd.google-apps.shortcut",
                parents=(parent_id,),
                shortcut_target_id=target_id,
                shortcut_target_mime_type=target_mime_type,
            )
            self.items[fid] = item
            return item

    def modify_file_bytes(
        self,
        file_id: str,
        new_content: bytes,
        *,
        modified_time: str = "2026-11-27T15:00:00Z",
    ) -> DriveItem:
        with self._lock:
            old = self.items[file_id]
            md5 = hashlib.md5(new_content).hexdigest()
            updated = DriveItem(
                file_id=old.file_id,
                name=old.name,
                mime_type=old.mime_type,
                parents=old.parents,
                md5_checksum=md5,
                modified_time=modified_time,
                size_bytes=len(new_content),
                trashed=old.trashed,
                app_properties=dict(old.app_properties),
            )
            self.items[file_id] = updated
            self.contents[file_id] = new_content
            return updated

    def delete_source_file(self, file_id: str) -> None:
        with self._lock:
            old = self.items[file_id]
            self.items[file_id] = DriveItem(
                file_id=old.file_id,
                name=old.name,
                mime_type=old.mime_type,
                parents=old.parents,
                md5_checksum=old.md5_checksum,
                modified_time=old.modified_time,
                size_bytes=old.size_bytes,
                trashed=True,
                app_properties=dict(old.app_properties),
            )

    def reset_counters(self) -> None:
        with self._lock:
            self.download_calls.clear()
            self.upload_calls.clear()
            self.update_content_calls.clear()
            self.update_metadata_calls.clear()
            self.trash_calls.clear()

    # DriveBackend protocol implementation
    def get_item(self, file_id: str) -> DriveItem | None:
        with self._lock:
            return self.items.get(file_id)

    def list_children(self, folder_id: str) -> list[DriveItem]:
        with self._lock:
            return [
                item
                for item in self.items.values()
                if folder_id in item.parents and not item.trashed
            ]

    def find_children_by_name(
        self,
        folder_id: str,
        name: str,
        *,
        mime_type: str | None = None,
    ) -> list[DriveItem]:
        with self._lock:
            result = []
            for item in self.items.values():
                if folder_id in item.parents and not item.trashed and item.name == name:
                    if mime_type is None or item.mime_type == mime_type:
                        result.append(item)
            return result

    def create_folder(
        self,
        parent_id: str,
        name: str,
        *,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem:
        with self._lock:
            fid = self._next_id("dir")
            item = DriveItem(
                file_id=fid,
                name=name,
                mime_type=FOLDER_MIME_TYPE,
                parents=(parent_id,),
                modified_time="2026-11-27T12:00:00Z",
                app_properties=dict(app_properties or {}),
            )
            self.items[fid] = item
            return item

    def download_file(
        self,
        file_id: str,
        dest_path: Path,
        *,
        expected_md5: str | None = None,
    ) -> str:
        with self._lock:
            self.download_calls.append(file_id)
            data = self.contents[file_id]
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(data)
        actual_md5 = hashlib.md5(data).hexdigest()
        if expected_md5 and actual_md5 != expected_md5:
            raise ValueError(f"MD5 mismatch: {expected_md5} != {actual_md5}")
        return actual_md5

    def upload_file(
        self,
        parent_id: str,
        name: str,
        local_path: Path,
        *,
        mime_type: str,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem:
        data = local_path.read_bytes()
        with self._lock:
            self.upload_calls.append((parent_id, name))
            return self.seed_file(
                parent_id,
                name,
                data,
                mime_type=mime_type,
                app_properties=app_properties,
            )

    def update_file_content(
        self,
        file_id: str,
        local_path: Path,
        *,
        mime_type: str,
        name: str | None = None,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem:
        data = local_path.read_bytes()
        with self._lock:
            self.update_content_calls.append(file_id)
            old = self.items[file_id]
            merged_props = dict(old.app_properties)
            if app_properties:
                merged_props.update(app_properties)
            updated = DriveItem(
                file_id=old.file_id,
                name=name if name is not None else old.name,
                mime_type=mime_type,
                parents=old.parents,
                md5_checksum=hashlib.md5(data).hexdigest(),
                modified_time="2026-11-27T16:00:00Z",
                size_bytes=len(data),
                trashed=old.trashed,
                app_properties=merged_props,
            )
            self.items[file_id] = updated
            self.contents[file_id] = data
            return updated

    def update_file_metadata(
        self,
        file_id: str,
        *,
        name: str | None = None,
        add_parents: list[str] | None = None,
        remove_parents: list[str] | None = None,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem:
        with self._lock:
            self.update_metadata_calls.append((file_id, name))
            old = self.items[file_id]
            parents = list(old.parents)
            if remove_parents:
                parents = [p for p in parents if p not in remove_parents]
            if add_parents:
                for p in add_parents:
                    if p not in parents:
                        parents.append(p)
            merged_props = dict(old.app_properties)
            if app_properties:
                merged_props.update(app_properties)
            updated = DriveItem(
                file_id=old.file_id,
                name=name if name is not None else old.name,
                mime_type=old.mime_type,
                parents=tuple(parents),
                md5_checksum=old.md5_checksum,
                modified_time="2026-11-27T16:00:00Z",
                size_bytes=old.size_bytes,
                trashed=old.trashed,
                app_properties=merged_props,
            )
            self.items[file_id] = updated
            return updated

    def trash_file(self, file_id: str) -> None:
        with self._lock:
            self.trash_calls.append(file_id)
            self.delete_source_file(file_id)

    def children_map(self, folder_id: str) -> dict[str, DriveItem]:
        return {item.name: item for item in self.list_children(folder_id)}


def make_image_only_pdf(lines: list[str], out_path: Path) -> None:
    """Create a rasterized image-only PDF with legible text (no embedded text layer)."""
    img = Image.new("RGB", (1400, 900), color="white")
    draw = ImageDraw.Draw(img)
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoMono-Regular.ttf",
    ):
        if Path(candidate).exists():
            font = ImageFont.truetype(candidate, 52)
            break
    else:
        font = ImageFont.load_default()

    y = 120
    for line in lines:
        draw.text((100, y), line, fill="black", font=font)
        y += 95

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path), "PDF", resolution=200.0)


class RasterTestRenderer:
    """Test NoteRenderer that renders UTF-8 payload text into a real image-only PDF."""

    def render_to_pdf(self, note_path: Path, temp_pdf_path: Path) -> RenderResult:
        raw = note_path.read_bytes()
        if raw.startswith(b"CORRUPT"):
            raise ValueError(f"Corrupt .note file: {note_path.name}")
        text = raw.decode("utf-8", errors="replace")
        lines = [line for line in text.splitlines() if line.strip()] or ["BLANK NOTE"]
        make_image_only_pdf(lines, temp_pdf_path)
        return RenderResult(temp_pdf_path=temp_pdf_path, page_count=1)


@pytest.fixture
def fake_drive() -> FakeDriveBackend:
    drive = FakeDriveBackend()
    drive.add_root_folder("src_root", "Supernote")
    drive.add_root_folder("dst_root", "Supernote_OCR")
    return drive


@pytest.fixture
def base_config(tmp_path: Path) -> PipelineConfig:
    return PipelineConfig(
        source_folder_id="src_root",
        destination_folder_id="dst_root",
        state_db_path=tmp_path / "state.db",
        temp_root=tmp_path / "tmp_work",
        max_workers=1,
    )


@pytest.fixture
def fixed_clock():
    return lambda: datetime(2026, 11, 27, 17, 30, 0, tzinfo=UTC)
