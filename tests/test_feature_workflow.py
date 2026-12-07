import unittest

import numpy as np
from PIL import Image

from app.search import (
    COMBINED_FEATURE_DIM, FEATURE_ORDER, build_combined_vector,
    extract_feature_groups, fit_pca, prepare_image, standardize_image,
    transform_with_pca,
)


class FeatureWorkflowTests(unittest.TestCase):
    def test_named_extraction_steps_and_invalid_group(self):
        image = standardize_image(Image.new('RGBA', (200, 100), (180, 90, 30, 255)))
        groups = extract_feature_groups(prepare_image(np.asarray(image)))
        self.assertEqual(tuple(groups), FEATURE_ORDER)
        combined = build_combined_vector(groups)
        self.assertEqual(combined.shape, (COMBINED_FEATURE_DIM,))
        self.assertAlmostEqual(float(np.linalg.norm(combined)), 1.0, places=5)
        groups['hog'].valid = False
        self.assertIsNone(build_combined_vector(groups))

    def test_pca_reconstruction_and_query_use_same_model(self):
        matrix = np.random.default_rng(42).normal(
            size=(6, COMBINED_FEATURE_DIM)).astype(np.float32)
        mean, components = fit_pca(matrix)
        self.assertEqual(components.shape, (5, COMBINED_FEATURE_DIM))
        projected = transform_with_pca(matrix, mean, components)
        np.testing.assert_allclose(projected @ components + mean, matrix, atol=3e-6)
        np.testing.assert_allclose(
            transform_with_pca(matrix[0], mean, components), projected[0], atol=1e-4)

    def test_pca_rejects_constant_data_and_wrong_query_dimension(self):
        with self.assertRaises(ValueError):
            fit_pca(np.zeros((3, COMBINED_FEATURE_DIM), dtype=np.float32))
        with self.assertRaises(ValueError):
            transform_with_pca(np.zeros(2), np.zeros(3), np.eye(3))
