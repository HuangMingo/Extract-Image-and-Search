"""Rebuild weighted vectors and PCA from existing DB features, without image extraction."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

import numpy as np
import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from app.search.config import DEFAULT_CONFIG, FEATURE_DIMS, FEATURE_ORDER, FEATURE_DB_COLUMNS, COMBINED_FEATURE_DIM
from app.search.index import LocalSearchIndex, SearchItem
from app.search.postgres import connect_database, vector_literal


def ensure_weights_only(previous, current):
    differences = {key for key in previous.keys() | current.keys()
                   if previous.get(key) != current.get(key)}
    if differences - {'weights'}:
        raise ValueError('Only weight changes are supported; extraction settings changed: '
                         + ', '.join(sorted(differences - {'weights'})))
    weights = dict(current['weights'])
    if (set(weights) != set(FEATURE_ORDER) or any(not np.isfinite(w) or w < 0 for w in weights.values())
            or not np.isclose(sum(weights.values()), 1.0)):
        raise ValueError('Weights must be finite, nonnegative and sum to one.')


def rebuild(output=None):
    output = output or PROJECT_ROOT / 'output/animal_group20_db/gabor_response_map_v1'
    with np.load(output / 'pca_model.npz', allow_pickle=False) as model:
        previous = json.loads(str(model['config_json']))
        previous_id = str(model['model_id'])
        previous_fingerprint = str(model['config_fingerprint'])
    current = json.loads(json.dumps(DEFAULT_CONFIG.as_dict()))
    ensure_weights_only(previous, current)
    backup = output / 'backups' / ('before_reweight_' + uuid4().hex[:12])
    backup.mkdir(parents=True)
    for name in ('features.npz', 'pca_model.npz', 'import_report.json', 'extraction_report.json'):
        if (output / name).is_file():
            shutil.copy2(output / name, backup / name)
    staged = backup / 'new'
    staged.mkdir()
    published = []
    try:
        with connect_database() as connection:
            # Concurrent searches remain allowed; concurrent writes wait until commit.
            connection.execute('LOCK TABLE public.animal IN SHARE ROW EXCLUSIVE MODE')
            fields = sql.SQL(', ').join(sql.SQL('{}::text AS {}').format(sql.Identifier(FEATURE_DB_COLUMNS[n]), sql.Identifier(n))
                                       for n in FEATURE_ORDER)
            with connection.cursor(row_factory=psycopg.rows.dict_row) as cursor:
                cursor.execute(sql.SQL('''SELECT id, image_path, class_name, {fields},
                    combined::text AS combined, pca_features::text AS pca_features,
                    pca_model_id, metadata
                    FROM public.animal ORDER BY id''').format(fields=fields))
                rows = cursor.fetchall()
            if len(rows) < 129:
                raise ValueError('PCA-128 requires at least 129 valid images.')
            if any(row['pca_model_id'] != previous_id
                   or row['metadata'].get('config_fingerprint') != previous_fingerprint for row in rows):
                raise ValueError('DB rows do not all match the saved PCA model/configuration.')
            # Backup exact original DB values, including unrelated metadata.
            (backup / 'db_rows.json').write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
            groups = {}
            for name, dim in FEATURE_DIMS.items():
                matrix = np.stack([np.fromstring(row[name].strip('[]'), sep=',', dtype=np.float32) for row in rows])
                if (matrix.shape != (len(rows), dim) or not np.isfinite(matrix).all()
                        or np.any(matrix < 0)
                        or not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5)):
                    raise ValueError(f'Invalid stored L2 feature vectors: {name}')
                groups[name] = matrix
            combined = np.concatenate([np.sqrt(DEFAULT_CONFIG.weight_map[name]) * groups[name]
                                       for name in FEATURE_ORDER], axis=1).astype(np.float32)
            items = [SearchItem(str(row['id']), row['image_path'], row['class_name']) for row in rows]
            index = LocalSearchIndex(items, combined, groups, target_pca_dim=128)
            if index.pca_dimension != 128:
                raise ValueError('Dataset does not support 128 PCA components.')
            model_id = hashlib.sha256(DEFAULT_CONFIG.fingerprint.encode() + index.mean.tobytes()
                                      + index.components.tobytes()).hexdigest()
            np.savez_compressed(staged / 'pca_model.npz', mean=index.mean, components=index.components,
                                model_id=model_id, config_fingerprint=DEFAULT_CONFIG.fingerprint,
                                config_json=json.dumps(DEFAULT_CONFIG.as_dict()), feature_order=np.array(FEATURE_ORDER))
            np.savez_compressed(staged / 'features.npz', image_paths=np.array([r['image_path'] for r in rows]),
                                labels=np.array([r['class_name'] for r in rows]), combined=combined,
                                pca_features=index.pca_vectors, pca_model_id=model_id,
                                **groups)
            print(f'[PCA] Rebuilt {len(rows)} vectors with weights {DEFAULT_CONFIG.weights}', flush=True)
            # Use a staging table to verify changes, including preservation of every original group.
            connection.execute(f'''CREATE TEMP TABLE reweight_updates (
                id bigint PRIMARY KEY, combined vector({COMBINED_FEATURE_DIM}), pca_features vector(128), metadata jsonb
            ) ON COMMIT DROP''')
            with connection.cursor() as cursor:
                with cursor.copy('COPY reweight_updates (id, combined, pca_features, metadata) FROM STDIN') as copy:
                    for i, row in enumerate(rows):
                        metadata = dict(row['metadata'])
                        metadata.update(config_version=DEFAULT_CONFIG.config_version,
                                        extractor_version=DEFAULT_CONFIG.extractor_version,
                                        config_fingerprint=DEFAULT_CONFIG.fingerprint,
                                        feature_weights=dict(DEFAULT_CONFIG.weights),
                                        parameters=DEFAULT_CONFIG.as_dict(),
                                        pca_model_path=(output / 'pca_model.npz').relative_to(PROJECT_ROOT).as_posix())
                        copy.write_row((row['id'], vector_literal(combined[i]),
                                        vector_literal(index.pca_vectors[i]), Jsonb(metadata)))
            original_digest = connection.execute('''SELECT md5(string_agg(
                id::text || image_path || coalesce(class_name,'') || hsv_global::text ||
                hsv_spatial::text || lbp_spatial::text || hog::text || gabor_spartial::text,
                '' ORDER BY id)) FROM public.animal''').fetchone()[0]
            updated = connection.execute('''UPDATE public.animal a SET combined=u.combined,
                pca_features=u.pca_features, pca_model_id=%s, metadata=u.metadata
                FROM reweight_updates u WHERE a.id=u.id''', (model_id,)).rowcount
            verified = connection.execute('''SELECT count(*) FROM public.animal a
                JOIN reweight_updates u USING(id) WHERE a.combined=u.combined
                AND a.pca_features=u.pca_features AND a.metadata=u.metadata
                AND a.pca_model_id=%s''', (model_id,)).fetchone()[0]
            current_digest = connection.execute('''SELECT md5(string_agg(
                id::text || image_path || coalesce(class_name,'') || hsv_global::text ||
                hsv_spatial::text || lbp_spatial::text || hog::text || gabor_spartial::text,
                '' ORDER BY id)) FROM public.animal''').fetchone()[0]
            if updated != len(rows) or verified != len(rows) or current_digest != original_digest:
                raise ValueError('Database verification failed; rolling back changes.')
            # Publish model/cache while transaction can still roll back.
            for name in ('pca_model.npz', 'features.npz'):
                os.replace(staged / name, output / name)
                published.append(name)
        # The database context committed successfully.
    except BaseException:
        for name in published:
            shutil.copy2(backup / name, output / name)
        raise
    report = {'updated': len(rows), 'pca_dimension': 128, 'pca_model_id': model_id,
              'previous_pca_model_id': previous_id, 'config_fingerprint': DEFAULT_CONFIG.fingerprint,
              'weights': dict(DEFAULT_CONFIG.weights), 'original_feature_columns_unchanged': True,
              'backup': str(backup.relative_to(PROJECT_ROOT)), 'status': 'committed'}
    (output / 'reweight_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == '__main__':
    rebuild()
