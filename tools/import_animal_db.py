"""Extract the current animal features and import into an existing pgvector table.

Credentials come from libpq environment variables / pgpass.conf, never source code.
Run from the repository root: .venv/Scripts/python.exe tools/import_animal_db.py
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.search.config import DEFAULT_CONFIG, FEATURE_DIMS, FEATURE_ORDER, FEATURE_DB_COLUMNS, COMBINED_FEATURE_DIM
from app.search.index import LocalSearchIndex, SearchItem
from app.search.pipeline import extract_features
from app.search.preprocess import prepare_image
from app.search.service import IMAGE_SUFFIXES, standardize_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def image_db_path(path):
    """Portable database path, relative to the repository rather than the cwd."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def connect():
    from app.search.postgres import connect_database
    return connect_database()


def inspect_schema(connection):
    rows = connection.execute("""
        SELECT a.attname, format_type(a.atttypid, a.atttypmod)
        FROM pg_attribute a
        WHERE a.attrelid = 'public.animal'::regclass
          AND a.attnum > 0 AND NOT a.attisdropped
    """).fetchall()
    columns = dict(rows)
    for name, dim in FEATURE_DIMS.items():
        column = FEATURE_DB_COLUMNS[name]
        if columns.get(column) != f'vector({dim})':
            raise ValueError(f'Invalid database column {column}: {columns.get(column)}')
    if columns.get('pca_features') != 'vector(128)':
        raise ValueError('Expected pca_features vector(128)')
    if 'combined' in columns and columns['combined'] != f'vector({COMBINED_FEATURE_DIM})':
        raise ValueError(f'Expected combined vector({COMBINED_FEATURE_DIM})')
    if not {'image_path', 'class_name', 'pca_model_id'} <= columns.keys():
        raise ValueError('Missing image_path / class_name / pca_model_id')
    return columns


def extract_dataset(root, destination):
    paths = sorted(p.resolve() for p in root.rglob('*')
                   if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f'No images found in {root}')
    destination.mkdir(parents=True, exist_ok=True)
    groups = {name: [] for name in FEATURE_ORDER}
    items, combined, failures = [], [], []
    for number, path in enumerate(paths, 1):
        try:
            with Image.open(path) as opened:
                normalized = standardize_image(opened)
            prepared = prepare_image(np.asarray(normalized, dtype=np.uint8))
            result = extract_features(prepared)
            if result.combined is None:
                raise ValueError('Invalid feature groups: ' + ', '.join(
                    name for name in FEATURE_ORDER if not result.features[name].valid))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            items.append(SearchItem(digest, image_db_path(path), path.parent.name))
            combined.append(result.combined)
            for name in FEATURE_ORDER:
                groups[name].append(result.features[name].l2_values)
        except (OSError, ValueError) as exc:
            failures.append({'image_path': str(path), 'error': str(exc)})
        if number % 25 == 0 or number == len(paths):
            print(f'[EXTRACT] {number}/{len(paths)}, valid={len(items)}, failed={len(failures)}', flush=True)
    report = {'discovered': len(paths), 'valid': len(items), 'failures': failures}
    (destination / 'extraction_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if len(items) < 129:
        raise ValueError('PCA-128 requires at least 129 valid images; see extraction_report.json')
    matrix = np.stack(combined)
    group_arrays = {name: np.stack(values) for name, values in groups.items()}
    index = LocalSearchIndex(items, matrix, group_arrays, target_pca_dim=128)
    if index.pca_dimension != 128:
        raise ValueError(f'PCA produced {index.pca_dimension} dimensions, database requires 128')
    model_id = hashlib.sha256(
        DEFAULT_CONFIG.fingerprint.encode() + index.mean.tobytes() + index.components.tobytes()
    ).hexdigest()
    # Save the transformation itself, not only the per-image projected vectors.
    np.savez_compressed(destination / 'pca_model.npz', mean=index.mean,
                        components=index.components, model_id=model_id,
                        config_fingerprint=DEFAULT_CONFIG.fingerprint,
                        config_json=json.dumps(DEFAULT_CONFIG.as_dict()),
                        feature_order=np.array(FEATURE_ORDER))
    np.savez_compressed(destination / 'features.npz',
                        image_paths=np.array([x.source for x in items]),
                        labels=np.array([x.label for x in items]),
                        combined=matrix, pca_features=index.pca_vectors,
                        pca_model_id=model_id, **group_arrays)
    report.update(pca_dimension=128, pca_model_id=model_id,
                  class_counts=dict(Counter(x.label for x in items)))
    (destination / 'extraction_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def vector_text(values):
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError('Expected a finite one-dimensional vector')
    return '[' + ','.join(format(float(x), '.9g') for x in array) + ']'


def export_pgadmin(destination):
    """Export for an already authenticated local pgAdmin session, no password needed."""
    import csv
    import shutil
    import tempfile
    names = ['image_path', 'class_name', *FEATURE_ORDER, 'combined', 'pca_features', 'pca_model_id', 'metadata']
    csv_path = (destination / 'animal_features.csv').resolve()
    with np.load(destination / 'features.npz', allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
        model_id = str(data['pca_model_id'])
        with np.load(destination / 'pca_model.npz', allow_pickle=False) as model:
            config = json.loads(str(model['config_json']))
            fingerprint = str(model['config_fingerprint'])
        metadata = json.dumps({'config_version': config['config_version'],
                               'extractor_version': config['extractor_version'],
                               'config_fingerprint': fingerprint,
                               'normalization': 'L2 per feature group',
                               'pca_dimension': 128, 'pca_normalization': 'none',
                               'feature_weights': dict(config['weights']),
                               'parameters': config,
                               'pca_model_path': image_db_path(destination / 'pca_model.npz')})
        with csv_path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow([FEATURE_DB_COLUMNS.get(n, n) for n in names])
            for i, path in enumerate(data['image_paths']):
                row = {'image_path': image_db_path(path), 'class_name': str(data['labels'][i]),
                       'pca_model_id': model_id, 'metadata': metadata}
                row.update({n: vector_text(data[n][i]) for n in (*FEATURE_ORDER, 'combined', 'pca_features')})
                writer.writerow([row[n] for n in names])
        expected = len(data['image_paths'])
    columns = [FEATURE_DB_COLUMNS.get(n, n) for n in names]
    fields = ', '.join(columns)
    updates = ', '.join(f'{n}=EXCLUDED.{n}' for n in columns if n != 'image_path')
    # Avoid Unicode filenames when PostgreSQL on Windows opens the CSV.
    server_copy_path = Path(tempfile.mkdtemp(prefix='animal_vectors_')) / csv_path.name
    shutil.copyfile(csv_path, server_copy_path)
    literal_path = server_copy_path.as_posix().replace("'", "''")
    statement = f"""-- Import the locally extracted dataset in the connected database.
BEGIN;
CREATE TEMP TABLE animal_import ON COMMIT DROP AS
SELECT {fields} FROM public.animal WITH NO DATA;
COPY animal_import ({fields}) FROM '{literal_path}'
WITH (FORMAT CSV, HEADER TRUE, ENCODING 'UTF8');
INSERT INTO public.animal ({fields})
SELECT {fields} FROM animal_import
ON CONFLICT (image_path) DO UPDATE SET {updates};
DO $$ BEGIN
  IF (SELECT count(*) FROM public.animal a JOIN animal_import i USING(image_path)
      WHERE a.pca_model_id = '{model_id}'
        AND vector_dims(a.pca_features)=128
        AND (a.pca_features <-> i.pca_features) < 0.000001
        AND (a.combined <-> i.combined) < 0.000001) <> {expected}
  THEN RAISE EXCEPTION 'Import verification failed'; END IF;
END $$;
COMMIT;
SELECT current_database() AS database_name, count(*) AS imported_rows,
       count(DISTINCT class_name) AS classes,
       min(vector_dims(pca_features)) AS pca_dimensions
FROM public.animal WHERE pca_model_id='{model_id}';
"""
    (destination / 'load_animal_pgadmin.sql').write_text(statement, encoding='utf-8')
    print(f'[EXPORT] {expected} rows: {csv_path}', flush=True)


def load_dataset(connection, destination):
    from psycopg import sql
    from psycopg.types.json import Jsonb
    columns = inspect_schema(connection)
    with np.load(destination / 'features.npz', allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
        model_id = str(data['pca_model_id'])
        with np.load(destination / 'pca_model.npz', allow_pickle=False) as model:
            fingerprint = str(model['config_fingerprint'])
            config = json.loads(str(model['config_json']))
            if str(model['model_id']) != model_id:
                raise ValueError('PCA model does not match extracted vectors')
        names = ['image_path', 'class_name', *FEATURE_ORDER, 'pca_features', 'pca_model_id']
        if 'combined' in columns:
            names.append('combined')
        for name in ('config_version', 'extractor_version', 'config_fingerprint', 'metadata'):
            if name in columns:
                names.append(name)
        query = sql.SQL('INSERT INTO public.animal ({}) VALUES ({}) ON CONFLICT (image_path) DO UPDATE SET {}').format(
            sql.SQL(',').join(sql.Identifier(FEATURE_DB_COLUMNS.get(n, n)) for n in names),
            sql.SQL(',').join(sql.Placeholder() for _ in names),
            sql.SQL(',').join(sql.SQL('{} = EXCLUDED.{}').format(sql.Identifier(FEATURE_DB_COLUMNS.get(n, n)), sql.Identifier(FEATURE_DB_COLUMNS.get(n, n)))
                             for n in names if n != 'image_path'))
        image_paths = [image_db_path(path) for path in data['image_paths']]
        count = len(image_paths)
        for i, path in enumerate(image_paths):
            row = {'image_path': path, 'class_name': str(data['labels'][i]),
                   'pca_model_id': model_id, 'pca_features': vector_text(data['pca_features'][i]),
                   'combined': vector_text(data['combined'][i]),
                   'config_version': config['config_version'],
                   'extractor_version': config['extractor_version'],
                   'config_fingerprint': fingerprint,
                   'metadata': Jsonb({'config_version': config['config_version'],
                                     'extractor_version': config['extractor_version'],
                                     'config_fingerprint': fingerprint,
                                     'normalization': 'L2 per feature group',
                                     'pca_normalization': 'none',
                                     'pca_dimension': 128,
                                     'feature_weights': dict(config['weights']),
                                     'parameters': config,
                                     'pca_model_path': image_db_path(destination / 'pca_model.npz')})}
            row.update({name: vector_text(data[name][i]) for name in FEATURE_ORDER})
            connection.execute(query, [row[n] for n in names])
        # Verify every imported path belongs to this model before committing.
        verified = connection.execute('SELECT count(*) FROM public.animal WHERE image_path = ANY(%s) AND pca_model_id = %s',
                                      (image_paths, model_id)).fetchone()[0]
        if verified != count:
            raise ValueError(f'Row verification failed: {verified}/{count}')
        sample = connection.execute('SELECT image_path, vector_dims(pca_features), pca_features <-> %s::vector AS distance FROM public.animal WHERE image_path = %s',
                                    (vector_text(data['pca_features'][0]), image_paths[0])).fetchone()
        if sample is None or sample[1] != 128 or abs(sample[2]) > 1e-6:
            raise ValueError('PCA roundtrip validation failed')
    print(f'[DB] Verified {count} rows; PCA roundtrip distance={sample[2]}', flush=True)
    return {'loaded': count, 'pca_model_id': model_id, 'pca_roundtrip_distance': sample[2]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('public'))
    parser.add_argument('--output', type=Path, default=Path('output/animal_group20_db/gabor_response_map_v1'))
    parser.add_argument('--extract-only', action='store_true')
    parser.add_argument('--load-only', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--export-pgadmin', action='store_true')
    args = parser.parse_args()
    if args.export_pgadmin:
        export_pgadmin(args.output)
        return
    if args.check:
        with connect() as connection:
            print(connection.execute('SELECT current_database(), current_user').fetchone())
            print(inspect_schema(connection))
        return
    if args.extract_only and args.load_only:
        parser.error('--extract-only and --load-only are mutually exclusive')
    if not args.load_only:
        print(json.dumps(extract_dataset(args.root, args.output), ensure_ascii=False), flush=True)
    if not args.extract_only:
        with connect() as connection:
            result = load_dataset(connection, args.output)
        # The context manager committed successfully at this point.
        args.output.joinpath('import_report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print('[DB] COMMITTED', flush=True)


if __name__ == '__main__':
    main()
