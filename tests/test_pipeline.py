from __future__ import annotations

import io
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from app.config import Settings
from app.services.image_processor import ImageProcessor, ProcessingError
from app.utils.image_utils import center_without_resize, expand_bbox, resize_and_center
from app.utils.input_files import preserve_uploaded_input
from app.utils.validation import ImageValidationError, load_validated_image


def image_bytes(size=(320, 180), fmt="JPEG") -> bytes:
    image = Image.new("RGB", size, "#e2e8f0")
    draw = ImageDraw.Draw(image)
    draw.rectangle((80, 20, 250, 170), fill="#d97706")
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


class FakeRemover:
    def remove(self, image):
        rgba = image.convert("RGBA")
        alpha = Image.new("L", image.size, 0)
        draw = ImageDraw.Draw(alpha)
        draw.ellipse((5, 3, image.width - 5, image.height - 3), fill=255)
        rgba.putalpha(alpha)
        return rgba


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings()

    def test_validation_decodes_real_image_content(self):
        image = load_validated_image(image_bytes(), self.settings)
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (320, 180))
        with self.assertRaises(ImageValidationError):
            load_validated_image(b"not an image", self.settings)

    def test_gradio_temporary_upload_is_copied_to_stable_input_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gradio_root = root / "gradio"
            upload = gradio_root / "request-id" / "snow_leopard_045.jpg"
            upload.parent.mkdir(parents=True)
            upload.write_bytes(image_bytes())

            with patch("app.utils.input_files.tempfile.gettempdir", return_value=str(root)):
                stable = preserve_uploaded_input(upload, root / "output")

            self.assertTrue(stable.is_file())
            self.assertEqual(stable.name, upload.name)
            self.assertNotEqual(stable, upload.resolve())
            self.assertEqual(stable.read_bytes(), upload.read_bytes())

    def test_bbox_padding_is_clamped(self):
        self.assertEqual(expand_bbox((0, 10, 100, 90), (120, 100), 0.1), (0, 2, 110, 98))

    def test_resize_preserves_ratio_and_transparency(self):
        source = Image.new("RGBA", (100, 50), (200, 100, 20, 255))
        result = resize_and_center(source, (224, 224), 0.9)
        self.assertEqual(result.mode, "RGBA")
        self.assertEqual(result.size, (224, 224))
        alpha_bbox = result.getchannel("A").getbbox()
        self.assertEqual(alpha_bbox[2] - alpha_bbox[0], 202)
        self.assertIn(alpha_bbox[3] - alpha_bbox[1], (100, 101))
        self.assertEqual(result.getpixel((0, 0))[3], 0)

    def test_center_without_resize_preserves_dimensions(self):
        source = Image.new("RGBA", (100, 50), (200, 100, 20, 255))
        result = center_without_resize(source, (320, 180))
        self.assertEqual(result.size, (320, 180))
        self.assertEqual(result.getchannel("A").getbbox(), (110, 65, 210, 115))

    def test_full_image_reaches_remover_without_crop(self):
        remover = Mock(wraps=FakeRemover())
        processor = ImageProcessor(self.settings, remover)
        result = processor.process(image_bytes())
        received = remover.remove.call_args.args[0]
        self.assertEqual(received.size, (320, 180))
        self.assertEqual(received.tobytes(), load_validated_image(image_bytes(), self.settings).tobytes())
        self.assertEqual(result.output.size, (320, 180))
        self.assertEqual(result.output.mode, "RGBA")
        self.assertEqual(result.output.getpixel((0, 0))[3], 0)
        self.assertEqual(result.metadata["preprocessing"], "birefnet_full_image")
        self.assertEqual(result.metadata["background_model"], "birefnet-general")
        self.assertGreaterEqual(result.metadata["processing_seconds"], 0)

    def test_removal_failure_is_reported(self):
        remover = Mock()
        remover.remove.side_effect = RuntimeError("empty mask")
        with self.assertRaises(ProcessingError) as caught:
            ImageProcessor(self.settings, remover).process(image_bytes())
        self.assertEqual(caught.exception.code, "BACKGROUND_REMOVAL_FAILED")

    def test_processor_bypasses_remover_for_any_existing_alpha(self):
        for alpha in (128, 255):
            with self.subTest(alpha=alpha):
                buffer = io.BytesIO()
                Image.new("RGBA", (320, 180), (90, 120, 180, alpha)).save(buffer, format="PNG")
                remover = Mock()
                result = ImageProcessor(self.settings, remover).process(buffer.getvalue())
                remover.remove.assert_not_called()
                self.assertEqual(result.metadata["preprocessing"], "existing_alpha")
                self.assertEqual(result.output.getchannel("A").getextrema(), (alpha, alpha))

    def test_search_processes_opaque_image_and_reuses_existing_alpha(self):
        from app.search.service import ImageSearchService

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "query.jpg"
            source.write_bytes(image_bytes())
            settings = replace(self.settings, output_directory=root / "output")
            remover = Mock(wraps=FakeRemover())
            processor = ImageProcessor(settings, remover)
            factory = Mock(return_value=processor)
            service = ImageSearchService(root / "public")
            service._index = Mock(pca_dimension=128)
            service._index.search.return_value = {
                "matches": [], "metric": "cosine", "fallback_used": False,
            }
            service._index.stats.return_value = {"images": 1}

            result = service.search(source, settings=settings, processor_factory=factory)
            details = json.loads(result.details_json)
            self.assertEqual(result.preprocessing, "birefnet_full_image")
            self.assertEqual(result.query_image.mode, "RGBA")
            self.assertEqual(result.query_image.size, (512, 512))
            self.assertIn("preprocessing", details["timings_seconds"])
            factory.assert_called_once()
            remover.remove.assert_called_once()

            opaque_rgba = root / "opaque_rgba.png"
            Image.new("RGBA", (512, 512), (90, 120, 180, 255)).save(opaque_rgba)
            result = service.search(opaque_rgba, settings=settings, processor_factory=factory)
            self.assertEqual(result.preprocessing, "existing_alpha")
            factory.assert_called_once()
            remover.remove.assert_called_once()

            transparent = root / "query.png"
            FakeRemover().remove(Image.new("RGB", (320, 180), "orange")).save(transparent)
            result = service.search(transparent, settings=settings, processor_factory=factory)
            self.assertEqual(result.preprocessing, "existing_alpha")
            factory.assert_called_once()
            remover.remove.assert_called_once()

    def test_ui_reuses_birefnet_processor(self):
        from app.ui import get_processor

        get_processor.cache_clear()
        try:
            with patch("app.ui.BackgroundRemover") as constructor:
                first = get_processor(self.settings)
                second = get_processor(self.settings)
                self.assertIs(first, second)
                constructor.assert_called_once_with(self.settings)
        finally:
            get_processor.cache_clear()

    def test_save_keeps_source_stem_and_uses_png(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = replace(self.settings, output_directory=Path(directory))
            processor = ImageProcessor(settings, FakeRemover())
            result = processor.process(image_bytes(), source_stem="tiger_001", save_output=True)
            expected = Path(directory) / "tiger_001.png"
            self.assertEqual(result.saved_path, expected)
            self.assertTrue(expected.is_file())
            with Image.open(expected) as saved:
                self.assertEqual(saved.mode, "RGBA")
                self.assertEqual(saved.size, (320, 180))

    def test_batch_processes_all_images_and_creates_zip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_directory = root / "output"
            first_directory = root / "first"
            second_directory = root / "second"
            first_directory.mkdir()
            second_directory.mkdir()
            first_image = first_directory / "animal.jpg"
            second_image = second_directory / "animal.jpg"
            first_image.write_bytes(image_bytes())
            second_image.write_bytes(image_bytes())

            settings = replace(self.settings, output_directory=output_directory)
            processor = ImageProcessor(settings, FakeRemover())
            result = processor.process_batch([first_image, second_image])

            self.assertEqual(result.success_count, 2)
            self.assertEqual(result.failure_count, 0)
            self.assertIsNotNone(result.archive_path)
            self.assertTrue(result.archive_path.is_file())
            with zipfile.ZipFile(result.archive_path) as archive:
                self.assertEqual(
                    set(archive.namelist()),
                    {"animal.png", "animal_2.png", "report.json"},
                )
                report = json.loads(archive.read("report.json"))
                self.assertEqual(
                    report["items"][0]["input_file"], str(first_image.resolve())
                )
                self.assertEqual(
                    report["items"][1]["input_file"], str(second_image.resolve())
                )

    def test_batch_uses_full_image(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "animal.jpg"
            source.write_bytes(image_bytes())
            settings = replace(self.settings, output_directory=root / "output")
            processor = ImageProcessor(settings, FakeRemover())

            result = processor.process_batch([source])

            self.assertEqual(result.success_count, 1)
            self.assertEqual(result.failure_count, 0)
            self.assertEqual(
                result.items[0].metadata["preprocessing"],
                "birefnet_full_image",
            )
            self.assertEqual(result.items[0].metadata["original_size"], [320, 180])
            self.assertTrue(result.archive_path.is_file())

    def test_batch_continues_after_invalid_image(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid_image = root / "valid.jpg"
            invalid_image = root / "invalid.jpg"
            valid_image.write_bytes(image_bytes())
            invalid_image.write_bytes(b"not an image")

            settings = replace(self.settings, output_directory=root / "output")
            processor = ImageProcessor(settings, FakeRemover())
            result = processor.process_batch([invalid_image, valid_image])

            self.assertEqual(result.success_count, 1)
            self.assertEqual(result.failure_count, 1)
            self.assertEqual(result.items[0].error_code, "INVALID_IMAGE")
            self.assertTrue(result.items[1].success)
            self.assertIsNotNone(result.archive_path)


if __name__ == "__main__":
    unittest.main()

