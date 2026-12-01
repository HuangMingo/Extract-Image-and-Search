from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app.search.config import DEFAULT_CONFIG, COMBINED_FEATURE_DIM, FEATURE_ORDER
from app.search.postgres import PostgresSearchIndex, vector_literal


class DatabaseSearchTests(unittest.TestCase):
    def test_env_password_preserves_special_characters_and_os_env_wins(self):
        import os
        from dotenv import set_key
        from app.search.postgres import connect_database
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / '.env'
            password = "literal${HOME} # with 'quotes' and \\\\slashes"
            set_key(path, 'PGPASSWORD', password, quote_mode='always')
            with patch('app.search.postgres.PROJECT_ROOT', Path(directory)), \
                 patch.dict(os.environ, {}, clear=True), \
                 patch('app.search.postgres.psycopg.connect') as connector:
                connect_database()
                self.assertEqual(connector.call_args.kwargs['password'], password)
                os.environ['PGPASSWORD'] = 'environment-value'
                connect_database()
                self.assertEqual(connector.call_args.kwargs['password'], 'environment-value')

    def test_rejects_invalid_vector(self):
        with self.assertRaises(ValueError):
            vector_literal([float('inf')])

    def test_rejects_incompatible_pca_before_querying_database(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npz'
            np.savez(path, mean=np.zeros(COMBINED_FEATURE_DIM),
                     components=np.zeros((128, COMBINED_FEATURE_DIM)),
                     model_id='test', config_fingerprint='old-config',
                     feature_order=np.array(FEATURE_ORDER))
            with self.assertRaisesRegex(ValueError, 'PCA'):
                PostgresSearchIndex(path)

    def test_rejects_query_with_other_extractor_configuration(self):
        index = PostgresSearchIndex.__new__(PostgresSearchIndex)
        index.fingerprint = DEFAULT_CONFIG.fingerprint
        query = SimpleNamespace(combined=np.ones(COMBINED_FEATURE_DIM),
                                config_fingerprint='different')
        with self.assertRaises(ValueError):
            index.search(query)

    def test_database_error_does_not_fall_back_to_local_images(self):
        from app.search.service import ImageSearchService
        service = ImageSearchService(Path('public'), backend='postgres')
        with patch('app.search.service.PostgresSearchIndex', side_effect=RuntimeError('database unavailable')):
            with self.assertRaisesRegex(RuntimeError, 'database unavailable'):
                service.get_index()
        self.assertIsNone(service._index)


if __name__ == '__main__':
    unittest.main()
