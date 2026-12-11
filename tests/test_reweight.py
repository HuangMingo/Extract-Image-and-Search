import json
import unittest
from app.search.config import DEFAULT_CONFIG
from tools.reweight_animal_db import ensure_weights_only


class ReweightTests(unittest.TestCase):
    def test_accepts_only_weight_change(self):
        config = json.loads(json.dumps(DEFAULT_CONFIG.as_dict()))
        previous = dict(config, weights=[['hsv_global', .2], ['hsv_spatial', .15],
                                       ['lbp_spatial', .1], ['hog', .25], ['gabor_response_map', .3]])
        ensure_weights_only(previous, config)

    def test_rejects_extractor_parameter_change(self):
        config = json.loads(json.dumps(DEFAULT_CONFIG.as_dict()))
        with self.assertRaisesRegex(ValueError, 'extraction settings'):
            ensure_weights_only(dict(config, gabor_rows=4), config)

    def test_rejects_invalid_weights(self):
        config = json.loads(json.dumps(DEFAULT_CONFIG.as_dict()))
        with self.assertRaisesRegex(ValueError, 'Weights'):
            ensure_weights_only(config, dict(config, weights=[[n, 0.5] for n, _ in config['weights']]))
