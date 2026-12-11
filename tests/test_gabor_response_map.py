from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from app.search.config import DEFAULT_CONFIG
from app.search.extractors import extract_gabor_response_map, extract_gabor_spatial
from app.search.presentation import build_feature_chart


class GaborResponseMapTests(unittest.TestCase):
    def prepared(self):
        return SimpleNamespace(gray_128=np.zeros((128, 128), dtype=np.uint8))

    def extract(self, response, mask=None, *, legacy=False):
        responses = [response] + [np.zeros_like(response) for _ in range(15)]
        mask = np.ones((128, 128), dtype=np.uint8) if mask is None else mask
        with patch('app.search.extractors._gabor_responses', return_value=(responses, mask)):
            extractor = extract_gabor_spatial if legacy else extract_gabor_response_map
            return extractor(self.prepared())

    def test_retains_position_lost_by_mean_std_inside_legacy_cell(self):
        left = np.zeros((128, 128), dtype=np.float32)
        right = left.copy()
        left[32:40, 32:40] = 2
        right[40:48, 40:48] = 2
        # Both patterns are inside the same 16x16 legacy statistics cell.
        np.testing.assert_array_equal(self.extract(left, legacy=True).values,
                                      self.extract(right, legacy=True).values)
        a, b = self.extract(left), self.extract(right)
        self.assertFalse(np.array_equal(a.l2_values, b.l2_values))
        self.assertEqual(a.dim, 4096)
        self.assertEqual(int(np.argmax(a.values)), 4 * 16 + 4)
        self.assertEqual(int(np.argmax(b.values)), 5 * 16 + 5)
        self.assertAlmostEqual(float(np.linalg.norm(a.l2_values)), 1.0, places=6)
        chart = build_feature_chart(a).dataframe
        self.assertEqual(chart.iloc[4 * 16 + 4]['Hàng'], 5)
        self.assertEqual(chart.iloc[4 * 16 + 4]['Cột'], 5)

    def test_excludes_masked_response_and_rejects_zero_vector(self):
        response = np.ones((128, 128), dtype=np.float32)
        feature = self.extract(response, np.zeros((128, 128), dtype=np.uint8))
        self.assertFalse(feature.valid)
        np.testing.assert_array_equal(feature.values, np.zeros(4096))

    def test_rejects_unsupported_map_layout(self):
        with self.assertRaisesRegex(ValueError, '16x16'):
            extract_gabor_response_map(self.prepared(), replace(DEFAULT_CONFIG, gabor_map_rows=8))


if __name__ == '__main__':
    unittest.main()
