from pathlib import Path
from dataclasses import replace
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from app.search.config import (DEFAULT_CONFIG, COMBINED_FEATURE_DIM, FEATURE_ORDER,
                               config_from_parameters)
from app.search.postgres import PostgresSearchIndex, vector_literal


class DatabaseSearchTests(unittest.TestCase):
    def connection(self, row):
        connection = MagicMock()
        connection.__enter__.return_value = connection
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchone.return_value = row
        return connection, cursor

    def config_row(self, config=DEFAULT_CONFIG, path='output/database/pca_model.npz'):
        return {'config_id': config.fingerprint,
                'parameters': json.loads(json.dumps(config.as_dict())),
                'pca_model_id': 'test', 'pca_model_path': str(path)}

    def save_model(self, path, config=DEFAULT_CONFIG, *, fingerprint=None, model_id='test'):
        np.savez(path, mean=np.zeros(COMBINED_FEATURE_DIM),
                 components=np.eye(128, COMBINED_FEATURE_DIM),
                 model_id=model_id,
                 config_fingerprint=fingerprint or config.fingerprint,
                 feature_order=np.array(FEATURE_ORDER))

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

    def test_rejects_incompatible_pca_before_search(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npz'
            self.save_model(path, fingerprint='old-config')
            connection, _ = self.connection(self.config_row())
            with self.assertRaisesRegex(ValueError, 'PCA'):
                PostgresSearchIndex(path, connection_factory=lambda: connection)

    def test_parameters_round_trip_preserves_fingerprint(self):
        config = replace(DEFAULT_CONFIG, weights=tuple(
            (name, 0.0 if name == 'hsv_global' else 0.25) for name in FEATURE_ORDER))
        parameters = json.loads(json.dumps(config.as_dict()))
        # PostgreSQL JSONB clients may represent a whole-number weight as int.
        parameters['weights'][0][1] = 0
        self.assertEqual(config_from_parameters(parameters).fingerprint, config.fingerprint)

    def test_invalid_weights_are_rejected(self):
        for weights in [
            [('hsv_global', -0.1), ('hsv_spatial', 0.2), ('lbp_spatial', 0.35), ('hog', 0.25), ('gabor_response_map', 0.3)],
            [(name, 0.1) for name in FEATURE_ORDER],
            [(name, float('nan')) for name in FEATURE_ORDER],
            [('hog', 0.2)] * 5,
        ]:
            with self.subTest(weights=weights):
                parameters = json.loads(json.dumps(DEFAULT_CONFIG.as_dict()))
                parameters['weights'] = weights
                with self.assertRaises(ValueError):
                    config_from_parameters(parameters)

    def test_missing_config_does_not_use_default_weights(self):
        connection, _ = self.connection(None)
        with self.assertRaisesRegex(ValueError, 'Không tìm thấy config_id'):
            PostgresSearchIndex(config_id='missing', connection_factory=lambda: connection)

    def test_modified_parameters_require_new_config_id(self):
        row = self.config_row()
        row['parameters']['config_version'] = 'changed'
        connection, _ = self.connection(row)
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            PostgresSearchIndex(connection_factory=lambda: connection)

    def test_model_id_must_match_database_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npz'
            self.save_model(path, model_id='wrong-model')
            connection, _ = self.connection(self.config_row())
            with self.assertRaisesRegex(ValueError, 'PCA'):
                PostgresSearchIndex(path, connection_factory=lambda: connection)

    def test_selected_database_weights_are_used_in_query_for_both_metrics(self):
        config = replace(DEFAULT_CONFIG, weights=tuple(
            (name, 0.7 if name == 'hog' else 0.3 if name == 'lbp_spatial' else 0.0)
            for name in FEATURE_ORDER))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npz'
            self.save_model(path, config)
            connection, cursor = self.connection(self.config_row(config))
            index = PostgresSearchIndex(path, config_id=config.fingerprint,
                                        connection_factory=lambda: connection)
            self.assertEqual(cursor.execute.call_args.args[1], (config.fingerprint,))
            self.assertIn('FROM public.animal', cursor.execute.call_args.args[0])
            self.assertNotIn('extraction_configs', cursor.execute.call_args.args[0])
            query = SimpleNamespace(combined=np.ones(COMBINED_FEATURE_DIM),
                                    config_fingerprint=config.fingerprint,
                                    features={name: SimpleNamespace(valid=True, l2_values=np.ones(2))
                                              for name in FEATURE_ORDER})
            row = {'id': 1, 'image_path': 'README.md', 'class_name': 'test',
                   'pca_distance': 0.1, 'score': 0.9,
                   **{name + '_score': 0.9 for name in FEATURE_ORDER}}
            for metric in ('cosine', 'euclidean'):
                cursor.fetchall.side_effect = [[row], [{'class_name': 'test', 'images': 1}]]
                response = index.search(query, metric=metric)
                statement, params = cursor.execute.call_args_list[-2].args
                rendered = statement.as_string()
                self.assertIn('"gabor_spartial"', rendered)
                self.assertNotIn('"gabor_response_map"', rendered)
                self.assertNotIn('"gabor_spatial"', rendered)
                self.assertIn('0.7 * "hog_score"', rendered)
                self.assertIn('0.3 * "lbp_spatial_score"', rendered)
                self.assertEqual(params['fingerprint'], config.fingerprint)
                self.assertEqual(response['metric'], metric)
                self.assertEqual(index.stats()['feature_weights'], dict(config.weights))

    def test_service_extracts_query_with_selected_database_configuration(self):
        from PIL import Image, ImageDraw
        from app.config import Settings
        from app.search.service import ImageSearchService
        config = replace(DEFAULT_CONFIG, weights=tuple((name, 0.2) for name in FEATURE_ORDER))
        index = MagicMock()
        index.config = config
        index.pca_dimension = 128
        index.stats.return_value = {'feature_weights': dict(config.weights)}
        index.search.return_value = {
            'matches': [{'rank': 1, 'source': 'query.png', 'score': 1.0,
                         'components': {name: 1.0 for name in FEATURE_ORDER}}],
            'metric': 'cosine', 'fallback_used': False}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'query.png'
            image = Image.new('RGBA', (512, 512), (0, 0, 0, 0))
            ImageDraw.Draw(image).ellipse((60, 40, 450, 480), fill=(180, 90, 30, 255))
            image.save(path)
            service = ImageSearchService(Path(directory), backend='postgres')
            with patch.object(service, 'get_index', return_value=index), \
                 patch('app.search.service.save_hog_visualization') as visualization:
                output = service.search(path, settings=Settings(output_directory=Path(directory)))
            details = json.loads(output.details_json)
            self.assertNotIn('gabor_response_map', output.details_json)
            self.assertEqual(details['feature_groups']['gabor_spartial']['dimension'], 4096)
            self.assertEqual(details['index']['feature_weights']['gabor_spartial'], 0.2)
            self.assertEqual(details['matches'][0]['components']['gabor_spartial'], 1.0)
            query = index.search.call_args.args[0]
            self.assertEqual(query.config_fingerprint, config.fingerprint)
            for name in FEATURE_ORDER:
                start = sum(query.features[n].dim for n in FEATURE_ORDER[:FEATURE_ORDER.index(name)])
                np.testing.assert_allclose(
                    query.combined[start:start + query.features[name].dim],
                    np.sqrt(0.2) * query.features[name].l2_values)
            self.assertEqual(visualization.call_args.kwargs['config'], config)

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
