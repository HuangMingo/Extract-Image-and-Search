from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from tools.grid_search_weights import evaluate_grid
from tools.optimize_retrieval_weights import duplicate_exclusions, refine_candidates


class WeightOptimizationTests(unittest.TestCase):
    def test_top5_objective_matches_brute_force_with_duplicate_exclusion(self):
        rng = np.random.default_rng(23)
        scores = rng.random((12, 12, 5))
        labels = np.array([0]*8 + [1]*4)
        excluded = np.eye(12, dtype=bool)
        excluded[0, 1] = excluded[1, 0] = True
        scores[excluded] = -1e6
        candidates = np.array([[0, .1, .35, .25, .3], [.2]*5])
        query_weights = 1/(2*np.bincount(labels)[labels])
        actual = evaluate_grid(scores, candidates, labels, query_weights)
        expected = []
        for weights in candidates:
            fused = np.einsum('ijk,k->ij', scores, weights)
            total = 0
            for q in range(12):
                top = np.lexsort((np.arange(12), -fused[q]))[:5]
                self.assertFalse(excluded[q, top].any())
                total += query_weights[q]*np.mean(labels[top] == labels[q])
            expected.append(total)
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_duplicate_detection_uses_decoded_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory)/f'{i}.png' for i in range(3)]
            Image.new('RGBA', (8, 8), (90, 20, 30, 255)).save(paths[0], compress_level=0)
            Image.new('RGBA', (8, 8), (90, 20, 30, 255)).save(paths[1], compress_level=9)
            Image.new('RGBA', (8, 8), (20, 90, 30, 255)).save(paths[2])
            mask, groups = duplicate_exclusions([
                {'id':i, 'image_path':str(p)} for i,p in enumerate(paths)])
            self.assertEqual(groups, [[0, 1]])
            self.assertTrue(mask[0, 1])
            self.assertFalse(mask[0, 2])
            self.assertTrue(mask.diagonal().all())

    def test_refinement_stays_on_simplex_and_contains_baseline(self):
        baseline = np.array([0, .1, .35, .25, .3])
        refined = refine_candidates(baseline[None, :], np.array([.5]), baseline)
        self.assertTrue((refined >= 0).all())
        np.testing.assert_allclose(refined.sum(axis=1), 1)
        self.assertTrue(np.any(np.all(np.isclose(refined, baseline), axis=1)))


if __name__ == '__main__':
    unittest.main()
