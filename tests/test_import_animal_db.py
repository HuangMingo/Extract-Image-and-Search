import unittest
import numpy as np

from tools.import_animal_db import inspect_schema, vector_text
from app.search.config import FEATURE_DIMS


class ConnectionStub:
    def __init__(self, columns):
        self.columns = columns

    def execute(self, query):
        return self

    def fetchall(self):
        return list(self.columns.items())


class ImportTests(unittest.TestCase):
    def test_vector_float32_roundtrip(self):
        values = np.array([0.0, 0.123456789, -0.987654321], dtype=np.float32)
        actual = np.fromstring(vector_text(values)[1:-1], sep=',', dtype=np.float32)
        np.testing.assert_array_equal(actual, values)

    def test_rejects_nonfinite_vector(self):
        with self.assertRaises(ValueError):
            vector_text([float('nan')])

    def test_schema_rejects_old_hog_dimension(self):
        columns = {name: f'vector({dim})' for name, dim in FEATURE_DIMS.items()}
        columns.update(pca_features='vector(128)', image_path='text', class_name='text', pca_model_id='text')
        inspect_schema(ConnectionStub(columns))
        columns['hog'] = 'vector(1764)'
        with self.assertRaisesRegex(ValueError, 'hog'):
            inspect_schema(ConnectionStub(columns))


if __name__ == '__main__':
    unittest.main()
