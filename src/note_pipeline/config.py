"""Typed configuration management for the Supernote Drive OCR pipeline."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_OLLAMA_OCR_PROMPT = (
    "Transcribe all handwritten and printed text visible in this note page verbatim. "
    "Preserve line breaks, headings, and bullet lists as written. "
    "Output ONLY the transcribed text with no preamble, explanation, or markdown code fences. "
    "If the page contains no text, output an empty string."
)


def _sanitize_folder_id_segment(folder_id: str) -> str:
    """Convert a Google Drive folder ID into a safe single directory name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", folder_id.strip())
    if cleaned in {"", ".", ".."}:
        return hashlib.sha256(folder_id.encode("utf-8")).hexdigest()[:16]
    return cleaned


class PipelineConfig(BaseSettings):
    """Runtime configuration loaded from YAML, environment variables, and CLI flags."""

    model_config = SettingsConfigDict(
        env_prefix="NOTE_PIPELINE_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    # Google Drive roots & auth
    source_folder_id: str = Field(..., min_length=1)
    destination_folder_id: str = Field(..., min_length=1)
    allow_same_source_and_dest: bool = False

    auth_mode: Literal["oauth", "service_account"] = "oauth"
    credentials_path: Path = Path("credentials.json")
    token_path: Path = Path("~/.config/supernote-drive-ocr/token.json")
    include_shared_drives: bool = True
    follow_shortcuts: bool = False

    # Local persistent state & ephemeral temp root
    state_db_path: Path = Path("~/.local/share/supernote-drive-ocr/state.db")
    sync_state_to_dest: bool = True
    temp_root: Path | None = None

    # Supernote rendering & embedded recognition options
    vectorize: bool = True
    enable_links: bool = False
    use_embedded_recognition: bool = True

    # Local offline OCR fallback backend ("ollama" Vision LLM default, or "tesseract")
    ocr_backend: Literal["ollama", "tesseract"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5vl:7b"
    ollama_think: bool = False
    ollama_timeout_seconds: float = Field(default=180.0, gt=0)
    ollama_prompt: str = DEFAULT_OLLAMA_OCR_PROMPT

    # Tesseract / OCRmyPDF options (used when ocr_backend == "tesseract")
    ocr_languages: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["eng"])
    ocr_force: bool = False
    ocr_deskew: bool = False
    ocr_optimize: int = Field(default=1, ge=0, le=3)
    ocr_jobs: int = Field(default=1, ge=1)
    ocr_pagesegmode: int | None = Field(default=None, ge=0, le=13)
    ocr_oversample: int | None = Field(default=None, ge=72, le=1200)
    ocr_strip_background: bool = False

    # Destination sync & preservation policies
    update_strategy: Literal["update_in_place", "replace_file"] = "update_in_place"
    collision_date_format: str = "%Y-%m-%d"
    collision_timezone: Literal["local", "utc"] = "local"
    unmanaged_collision_policy: Literal["skip", "postfix_existing", "postfix_new"] = "skip"

    # Execution concurrency
    max_workers: int = Field(default=2, ge=1, le=16)

    @field_validator("credentials_path", "token_path", "state_db_path", mode="after")
    @classmethod
    def _expand_path(cls, value: Path) -> Path:
        return value.expanduser()

    @field_validator("temp_root", mode="after")
    @classmethod
    def _expand_optional_path(cls, value: Path | None) -> Path | None:
        return value.expanduser() if value is not None else None

    @field_validator("ollama_base_url", mode="after")
    @classmethod
    def _normalize_ollama_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned:
            raise ValueError("ollama_base_url must not be empty")
        return cleaned

    @field_validator("ollama_model", mode="after")
    @classmethod
    def _validate_ollama_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("ollama_model must not be empty")
        return cleaned

    @field_validator("ocr_languages", mode="before")
    @classmethod
    def _parse_languages(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                return json.loads(stripped)
            return [part.strip() for part in stripped.split(",") if part.strip()]
        return value

    @field_validator("ocr_languages", mode="after")
    @classmethod
    def _validate_languages(cls, value: list[str]) -> list[str]:
        cleaned = [lang.strip() for lang in value if lang.strip()]
        if not cleaned:
            raise ValueError("ocr_languages must contain at least one language code")
        return cleaned

    @model_validator(mode="after")
    def _validate_distinct_roots(self) -> PipelineConfig:
        if (
            not self.allow_same_source_and_dest
            and self.source_folder_id == self.destination_folder_id
        ):
            raise ValueError(
                "source_folder_id and destination_folder_id must be distinct unless "
                "allow_same_source_and_dest is explicitly set to true"
            )
        return self

    def resolved_state_db_path(self) -> Path:
        """Return the local SQLite path partitioned under destination_folder_id.

        Example:
            ~/.local/share/supernote-drive-ocr/state.db
            -> ~/.local/share/supernote-drive-ocr/<destination_folder_id>/state.db
        """
        partition = _sanitize_folder_id_segment(self.destination_folder_id)
        if self.state_db_path.parent.name == partition:
            return self.state_db_path
        return self.state_db_path.parent / partition / self.state_db_path.name

    def compute_pipeline_signature(self) -> str:
        """Compute a deterministic signature of rendering + OCR settings.

        Changing any rendering or OCR parameter alters this signature and triggers
        re-rendering and re-OCR on the next sync run.
        """
        payload: dict[str, Any] = {
            "renderer": "supernotelib",
            "vectorize": self.vectorize,
            "enable_links": self.enable_links,
            "use_embedded_recognition": self.use_embedded_recognition,
            "ocr_backend": self.ocr_backend,
            "ocr_strip_background": self.ocr_strip_background,
        }
        if self.ocr_backend == "ollama":
            payload["ollama_model"] = self.ollama_model
            payload["ollama_think"] = self.ollama_think
            payload["ollama_prompt_sha256"] = hashlib.sha256(
                self.ollama_prompt.encode("utf-8")
            ).hexdigest()[:16]
        else:
            payload["ocr_engine"] = "ocrmypdf_tesseract"
            payload["ocr_languages"] = sorted(self.ocr_languages)
            payload["ocr_force"] = self.ocr_force
            payload["ocr_deskew"] = self.ocr_deskew
            payload["ocr_optimize"] = self.ocr_optimize
            payload["ocr_pagesegmode"] = self.ocr_pagesegmode
            payload["ocr_oversample"] = self.ocr_oversample
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]


def load_config(
    config_path: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> PipelineConfig:
    """Load PipelineConfig from optional YAML file, env vars, and CLI overrides.

    Precedence (highest to lowest):
      1. Explicit overrides (e.g., CLI flags)
      2. Environment variables (NOTE_PIPELINE_*)
      3. YAML config file values
      4. Model defaults
    """
    yaml_data: dict[str, Any] = {}
    if config_path is not None:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if raw is not None:
            if not isinstance(raw, dict):
                raise ValueError(f"Config file {config_path} must contain a YAML mapping")
            yaml_data = raw

    # Load env-only values first to respect env > yaml precedence cleanly.
    # Pydantic-settings gives init kwargs highest precedence over env vars, so we
    # merge yaml -> env -> overrides explicitly.
    merged = dict(yaml_data)

    # Apply matching NOTE_PIPELINE_* environment variables on top of YAML.
    import os

    prefix = "NOTE_PIPELINE_"
    for field_name in PipelineConfig.model_fields:
        env_key = f"{prefix}{field_name.upper()}"
        if env_key in os.environ:
            raw_val = os.environ[env_key]
            if field_name == "ocr_languages" and not raw_val.strip().startswith("["):
                merged[field_name] = [part.strip() for part in raw_val.split(",") if part.strip()]
            else:
                merged[field_name] = raw_val

    if overrides:
        for key, value in overrides.items():
            if value is not None:
                merged[key] = value

    return PipelineConfig(**merged)
