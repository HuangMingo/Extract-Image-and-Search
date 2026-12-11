import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import MagicMock
import numpy as np

from tools.import_animal_db import inspect_schema, vector_text, load_dataset
from app.search.config import FEATURE_DIMS, FEATURE_DB_COLUMNS, DEFAULT_CONFIG, COMBINED_FEATURE_DIM


class ConnectionStub:
    def __init__(self, columns):
        self.columns = columns

    def execute(self, query):
        return self

    def fetchall(self):
        return list(self.columns.items())


class ImportTests(unittest.TestCase):
    def test_import_maps_descriptor_to_renamed_column(self):
        columns = {FEATURE_DB_COLUMNS[n]: f'vector({d})' for n, d in FEATURE_DIMS.items()}
        columns.update(combined=f'vector({COMBINED_FEATURE_DIM})', pca_features='vector(128)',
                       image_path='text', class_name='text', pca_model_id='text', metadata='jsonb')
        schema, inserted, verified, sample = [MagicMock() for _ in range(4)]
        schema.fetchall.return_value = list(columns.items())
        verified.fetchone.return_value = (1,)
        sample.fetchone.return_value = ('public/test.png', 128, 0.0)
        connection = MagicMock()
        connection.execute.side_effect = [schema, inserted, verified, sample]
        from tools.import_animal_db import PROJECT_ROOT
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / 'output') as directory:
            path = Path(directory)
            np.savez(path / 'features.npz', image_paths=['public/test.png'], labels=['test'],
                     pca_model_id='model', combined=np.zeros((1, COMBINED_FEATURE_DIM)),
                     pca_features=np.zeros((1, 128)),
                     **{n: np.ones((1, d), dtype=np.float32) for n, d in FEATURE_DIMS.items()})
            np.savez(path / 'pca_model.npz', model_id='model',
                     config_fingerprint=DEFAULT_CONFIG.fingerprint,
                     config_json=json.dumps(DEFAULT_CONFIG.as_dict()))
            load_dataset(connection, path)
        statement = connection.execute.call_args_list[1].args[0].as_string()
        self.assertIn('"gabor_spartial"', statement)
        self.assertNotIn('"gabor_spatial"', statement)
        self.assertNotIn('"gabor_response_map"', statement)

    def test_vector_float32_roundtrip(self):
        values = np.array([0.0, 0.123456789, -0.987654321], dtype=np.float32)
        actual = np.fromstring(vector_text(values)[1:-1], sep=',', dtype=np.float32)
        np.testing.assert_array_equal(actual, values)

    def test_rejects_nonfinite_vector(self):
        with self.assertRaises(ValueError):
            vector_text([float('nan')])

    def test_schema_rejects_old_hog_dimension(self):
        columns = {FEATURE_DB_COLUMNS[name]: f'vector({dim})' for name, dim in FEATURE_DIMS.items()}
        columns.update(pca_features='vector(128)', image_path='text', class_name='text', pca_model_id='text')
        inspect_schema(ConnectionStub(columns))
        columns['hog'] = 'vector(1764)'
        with self.assertRaisesRegex(ValueError, 'hog'):
            inspect_schema(ConnectionStub(columns))


if __name__ == '__main__':
    unittest.main()
