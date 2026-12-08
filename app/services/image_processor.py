from __future__ import annotations

from dataclasses import dataclass
import io
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Sequence
from uuid import uuid4
import zipfile

from PIL import Image

from app.config import Settings
from app.utils.image_utils import center_without_resize
from app.utils.input_files import preserve_uploaded_input
from app.utils.validation import ImageValidationError, load_validated_image

LOGGER = logging.getLogger(__name__)


class ProcessingError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def as_dict(self) -> dict[str, Any]:
        return {"success": False, "error_code": self.code, "message": self.message}


@dataclass(slots=True)
class ProcessingResult:
    output: Image.Image
    preview: Image.Image
    metadata: dict[str, Any]
    saved_path: Path | None = None

    def png_bytes(self) -> bytes:
        buffer = io.BytesIO()
        self.output.save(buffer, format="PNG")
        return buffer.getvalue()


@dataclass(slots=True)
class BatchItemResult:
    source_name: str
    success: bool
    input_file: str | None = None
    saved_path: Path | None = None
    metadata: dict[str, Any] | None = None
    error_code: str | None = None
    message: str | None = None

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "source_name": self.source_name,
            "success": self.success,
        }
        if self.input_file is not None:
            result["input_file"] = self.input_file
        if self.saved_path is not None:
            result["saved_path"] = str(self.saved_path)
        if self.metadata is not None:
            result["metadata"] = self.metadata
        if self.error_code is not None:
            result["error_code"] = self.error_code
        if self.message is not None:
            result["message"] = self.message
        return result


@dataclass(slots=True)
class BatchProcessingResult:
    items: list[BatchItemResult]
    archive_path: Path | None

    @property
    def success_count(self) -> int:
        return sum(item.success for item in self.items)

    @property
    def failure_count(self) -> int:
        return len(self.items) - self.success_count

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": len(self.items),
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "archive_path": str(self.archive_path) if self.archive_path else None,
            "items": [item.as_dict() for item in self.items],
        }


class ImageProcessor:
    def __init__(self, settings: Settings, background_remover: Any) -> None:
        self.settings = settings
        self.background_remover = background_remover

    def process(
        self,
        source: str | Path | bytes,
        save_output: bool = False,
        save_directory: str | Path | None = None,
        source_stem: str | None = None,
    ) -> ProcessingResult:
        """Reuse an existing alpha channel, otherwise segment the complete image."""
        started = time.perf_counter()
        try:
            image = load_validated_image(source, self.settings, preserve_alpha=True)
        except ImageValidationError as exc:
            raise ProcessingError("INVALID_IMAGE", str(exc)) from exc
        source_stem = source_stem or (Path(source).stem if isinstance(source, (str, Path)) else "animal_result")
        has_alpha = "A" in image.getbands()
        try:
            removed = image if has_alpha else self.background_remover.remove(image)
            output = center_without_resize(removed, image.size)
        except (RuntimeError, ValueError, OSError, MemoryError) as exc:
            code = "OUT_OF_MEMORY" if isinstance(exc, MemoryError) else "BACKGROUND_REMOVAL_FAILED"
            raise ProcessingError(code, str(exc)) from exc

        metadata = {
            "success": True,
            "preprocessing": "existing_alpha" if has_alpha else "birefnet_full_image",
            "background_model": None if has_alpha else self.settings.rembg_model,
            "original_size": list(image.size),
            "output_size": list(output.size),
            "resized": False,
            "processing_seconds": round(time.perf_counter() - started, 3),
        }
        preview = image.copy()
        saved_path = None
        if save_output:
            safe_stem = Path(source_stem).name or "animal_result"
            target_directory = Path(save_directory) if save_directory is not None else self.settings.output_directory
            saved_path = target_directory / f"{safe_stem}.png"
            try:
                saved_path.parent.mkdir(parents=True, exist_ok=True)
                output.save(saved_path, format="PNG")
                LOGGER.info("[SAVE] path=%s", saved_path)
                metadata["saved_path"] = str(saved_path)
            except OSError as exc:
                raise ProcessingError("SAVE_FAILED", f"Không thể lưu ảnh: {exc}") from exc
        return ProcessingResult(output, preview, metadata, saved_path)

    def process_batch(
        self,
        sources: Sequence[str | Path],
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> BatchProcessingResult:
        """Process every uploaded image, continuing when an individual file fails."""
        if not sources:
            raise ProcessingError("EMPTY_BATCH", "Vui lòng chọn một thư mục có ảnh.")

        batch_id = f"batch_{time.strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
        batch_directory = self.settings.output_directory / batch_id
        items: list[BatchItemResult] = []
        used_stems: dict[str, int] = {}
        total = len(sources)

        for index, source in enumerate(sources, start=1):
            source_path = Path(source)
            source_name = source_path.name
            try:
                input_file = preserve_uploaded_input(source_path, batch_directory)
                base_stem = Path(input_file).stem or "animal_result"
                occurrence = used_stems.get(base_stem, 0) + 1
                used_stems[base_stem] = occurrence
                result = self.process(
                    input_file,
                    source_stem=base_stem if occurrence == 1 else f"{base_stem}_{occurrence}",
                    save_output=True,
                    save_directory=batch_directory,
                )
                items.append(
                    BatchItemResult(
                        source_name=source_name,
                        success=True,
                        input_file=str(input_file),
                        saved_path=result.saved_path,
                        metadata=result.metadata,
                    )
                )
            except ProcessingError as exc:
                LOGGER.warning("[BATCH] source=%s code=%s message=%s", source_name, exc.code, exc.message)
                items.append(
                    BatchItemResult(
                        source_name=source_name,
                        success=False,
                        input_file=str(input_file),
                        error_code=exc.code,
                        message=exc.message,
                    )
                )
            except OSError as exc:
                LOGGER.warning("[BATCH] source=%s code=INVALID_IMAGE message=%s", source_name, exc)
                items.append(
                    BatchItemResult(
                        source_name=source_name,
                        success=False,
                        input_file=str(source_path.resolve()),
                        error_code="INVALID_IMAGE",
                        message=str(exc),
                    )
                )
            finally:
                if progress_callback is not None:
                    progress_callback(index, total, source_name)

        successful_paths = [item.saved_path for item in items if item.saved_path is not None]
        archive_path = None
        if successful_paths:
            batch_directory.mkdir(parents=True, exist_ok=True)
            report_path = batch_directory / "report.json"
            report = {
                "total": len(items),
                "success_count": sum(item.success for item in items),
                "failure_count": sum(not item.success for item in items),
                "items": [item.as_dict() for item in items],
            }
            try:
                report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                archive_path = self.settings.output_directory / f"{batch_id}.zip"
                with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    for saved_path in successful_paths:
                        archive.write(saved_path, arcname=saved_path.name)
                    archive.write(report_path, arcname=report_path.name)
                LOGGER.info("[SAVE] batch_archive=%s", archive_path)
            except OSError as exc:
                raise ProcessingError("SAVE_FAILED", f"Không thể tạo file ZIP: {exc}") from exc

        return BatchProcessingResult(items=items, archive_path=archive_path)

