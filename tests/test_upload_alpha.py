from pathlib import Path
import tempfile
import unittest

import gradio as gr
from gradio.components.image import ImageData
import numpy as np
from PIL import Image

from app.config import Settings
from app.ui import build_ui
from app.search.service import ImageSearchService


class UploadAlphaTests(unittest.TestCase):
    def test_jpeg_upload_preserves_rgb_without_rgba_conversion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'flickr_wild_000013.jpg'
            Image.new('RGB', (320, 180), (90, 120, 180)).save(path)
            ui = build_ui(settings=Settings(output_directory=Path(directory)))
            upload = next(c for c in ui.blocks.values()
                          if isinstance(c, gr.Image) and c.label == 'Kéo thả hoặc chọn ảnh')
            result = upload.preprocess(ImageData(path=str(path), orig_name=path.name))
            self.assertEqual(Path(result), path)
            with Image.open(result) as restored:
                self.assertEqual(restored.mode, 'RGB')
                self.assertEqual(restored.size, (320, 180))
            self.assertFalse(ImageSearchService._has_alpha_channel(result))

    def test_upload_preserves_transparent_pixels_for_background_bypass(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Image.new('RGBA', (512, 512), (0, 0, 0, 0))
            image.paste((90, 120, 180, 255), (100, 100, 400, 400))
            path = Path(directory) / 'segmented.png'
            image.save(path)
            ui = build_ui(settings=Settings(output_directory=Path(directory)))
            upload = next(c for c in ui.blocks.values()
                          if isinstance(c, gr.Image) and c.label == 'Kéo thả hoặc chọn ảnh')
            result = upload.preprocess(ImageData(path=str(path), orig_name=path.name))
            self.assertTrue(ImageSearchService._has_alpha_channel(result))
            with Image.open(result) as restored:
                np.testing.assert_array_equal(np.asarray(restored), np.asarray(image))

    def test_opaque_rgba_image_bypasses_background_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'opaque.png'
            Image.new('RGBA', (512, 512), (90, 120, 180, 255)).save(path)
            self.assertTrue(ImageSearchService._has_alpha_channel(path))
