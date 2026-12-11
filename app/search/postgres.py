"""pgvector search using the same feature configuration and saved PCA as ingestion."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import psycopg
from psycopg import sql
from dotenv import dotenv_values

from . import config as search_config
from .config import COMBINED_FEATURE_DIM, FEATURE_ORDER, FEATURE_DB_COLUMNS, config_from_parameters
from .pca import transform_with_pca

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def connect_database(*, dbname: str | None = None):
    path = PROJECT_ROOT / '.env'
    params = {'host': 'localhost', 'port': 5432, 'dbname': 'animal_group20_db', 'user': 'postgres'}
    # Preserve literal '$' characters in passwords; process env takes precedence.
    values = dotenv_values(path, encoding='utf-8', interpolate=False) if path.is_file() else {}
    for key in ('host', 'port', 'dbname', 'user', 'password'):
        variable = {'dbname': 'PGDATABASE', 'password': 'PGPASSWORD'}.get(key, 'PG' + key.upper())
        value = os.environ.get(variable, values.get(variable))
        if value is not None and value != '':
            params[key] = value
    if dbname is not None:
        params['dbname'] = dbname
    try:
        return psycopg.connect(**params, connect_timeout=5)
    except psycopg.Error as exc:
        raise RuntimeError('Không kết nối được PostgreSQL. Kiểm tra .env hoặc biến môi trường PGHOST/PGPORT/PGDATABASE/PGUSER/PGPASSWORD.') from exc


def vector_literal(values):
    vector = np.asarray(values, dtype=np.float32)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError('Vector phải là mảng một chiều có giá trị hữu hạn.')
    return '[' + ','.join(format(float(x), '.9g') for x in vector) + ']'


class PostgresSearchIndex:
    def __init__(self, model_path: Path | None = None, *, config_id: str | None = None,
                 connection_factory=None):
        self.connection_factory = connection_factory or connect_database
        selected_id = search_config.SEARCH_CONFIG_ID if config_id is None else config_id
        try:
            with self.connection_factory() as connection:
                with connection.cursor(row_factory=psycopg.rows.dict_row) as cursor:
                    cursor.execute('''
                        SELECT metadata->>'config_fingerprint' AS config_id,
                               metadata->'parameters' AS parameters, pca_model_id,
                               metadata->>'pca_model_path' AS pca_model_path
                        FROM public.animal
                        WHERE metadata->>'config_fingerprint' = %s
                          AND pca_features IS NOT NULL
                        ORDER BY id LIMIT 1''', (selected_id,))
                    row = cursor.fetchone()
        except psycopg.Error as exc:
            raise RuntimeError('Không đọc được cấu hình từ metadata của bảng animal trong PostgreSQL.') from exc
        if row is None:
            raise ValueError(f'Không tìm thấy config_id {selected_id!r} trong metadata của bảng animal.')
        self.config = config_from_parameters(row['parameters'])
        if self.config.fingerprint != row['config_id']:
            raise ValueError('config_id không khớp fingerprint của parameters trong database.')
        self.fingerprint = row['config_id']
        relative = Path(row['pca_model_path'])
        path = Path(model_path) if model_path is not None else (PROJECT_ROOT / relative).resolve()
        if model_path is None and (relative.is_absolute() or not path.is_relative_to(PROJECT_ROOT)):
            raise ValueError('pca_model_path phải là đường dẫn tương đối trong dự án.')
        if not path.is_file():
            raise ValueError(f'Không tìm thấy file PCA cho config_id {selected_id!r}.')
        with np.load(path, allow_pickle=False) as model:
            self.mean = model['mean'].copy()
            self.components = model['components'].copy()
            self.model_id = str(model['model_id'])
            model_fingerprint = str(model['config_fingerprint'])
            order = model['feature_order'].tolist()
        if (model_fingerprint != self.fingerprint or self.model_id != row['pca_model_id']
                or order != list(FEATURE_ORDER)
                or self.mean.shape != (COMBINED_FEATURE_DIM,)
                or self.components.shape != (128, COMBINED_FEATURE_DIM)
                or not np.isfinite(self.mean).all() or not np.isfinite(self.components).all()):
            raise ValueError('Mô hình PCA không khớp cấu hình trích xuất hiện tại. Cần nạp lại bộ dữ liệu.')
        self.pca_dimension = 128
        self._stats = {}

    def search(self, query, *, top_k=5, metric='cosine'):
        if query.combined is None or query.config_fingerprint != self.fingerprint:
            raise ValueError('Đặc trưng ảnh truy vấn không khớp mô hình PCA.')
        selected = metric if metric in {'cosine', 'euclidean'} else 'cosine'
        limit = max(1, min(int(top_k), 30))
        pca = transform_with_pca(query.combined, self.mean, self.components)
        if selected == 'cosine' and float(np.linalg.norm(pca)) <= 1e-12:
            raise ValueError('Vector PCA truy vấn có norm bằng 0.')
        params = {'pca': vector_literal(pca), 'model': self.model_id,
                  'fingerprint': self.fingerprint, 'limit': limit}
        expressions = []
        op = sql.SQL('<=>') if selected == 'cosine' else sql.SQL('<->')
        for name in FEATURE_ORDER:
            feature = query.features[name]
            if not feature.valid:
                raise ValueError(f'Đặc trưng {name} không hợp lệ.')
            params[name] = vector_literal(feature.l2_values)
            distance = sql.SQL('{} {} {}::vector').format(sql.Identifier(FEATURE_DB_COLUMNS[name]), op, sql.Placeholder(name))
            score = (sql.SQL('GREATEST(0.0, LEAST(1.0, 1.0 - ({})))') if selected == 'cosine'
                     else sql.SQL('1.0 / (1.0 + ({}))')).format(distance)
            expressions.append(sql.SQL('{} AS {}').format(score, sql.Identifier(name + '_score')))
        weighted = sql.SQL(' + ').join(
            sql.SQL('{} * {}').format(sql.Literal(weight), sql.Identifier(name + '_score'))
            for name, weight in self.config.weights)
        statement = sql.SQL('''
            WITH scored AS (
                SELECT id, image_path, class_name, {scores},
                       pca_features {op} %(pca)s::vector AS pca_distance
                FROM public.animal
                WHERE pca_model_id = %(model)s AND pca_features IS NOT NULL
                  AND metadata->>'config_fingerprint' = %(fingerprint)s
            )
            SELECT *, ({weighted}) AS score FROM scored
            ORDER BY score DESC, pca_distance ASC, id ASC LIMIT %(limit)s
        ''').format(scores=sql.SQL(',').join(expressions), op=op, weighted=weighted)
        try:
            with self.connection_factory() as connection:
                with connection.cursor(row_factory=psycopg.rows.dict_row) as cursor:
                    cursor.execute(statement, params)
                    rows = cursor.fetchall()
                    cursor.execute('''SELECT class_name, count(*) AS images FROM public.animal
                        WHERE pca_model_id=%s AND metadata->>'config_fingerprint'=%s
                        GROUP BY class_name''', (self.model_id, self.fingerprint))
                    counts = cursor.fetchall()
        except psycopg.Error as exc:
            raise RuntimeError('Truy vấn PostgreSQL thất bại. Kiểm tra bảng animal và extension pgvector.') from exc
        if not rows:
            raise ValueError('Database chưa có ảnh khớp mô hình PCA và cấu hình hiện tại. Cần nạp dữ liệu trước.')
        matches = []
        for rank, row in enumerate(rows, 1):
            relative = Path(row['image_path'])
            source = (PROJECT_ROOT / relative).resolve()
            if relative.is_absolute() or not source.is_relative_to(PROJECT_ROOT) or not source.is_file():
                raise ValueError(f"Không tìm thấy ảnh trong dự án: {row['image_path']}")
            distance = float(row['pca_distance'])
            matches.append({'rank': rank, 'image_id': str(row['id']), 'source': str(source),
                            'label': row['class_name'], 'score': float(row['score']),
                            'pca_distance': distance,
                            'pca_similarity': float(np.clip(1 - distance / 2, 0, 1)) if selected == 'cosine' else 1 / (1 + distance),
                            'components': {name: float(row[name + '_score']) for name in FEATURE_ORDER}})
        self._stats = {'images': sum(row['images'] for row in counts),
                       'groups': {row['class_name']: row['images'] for row in counts},
                       'input_dimension': COMBINED_FEATURE_DIM, 'pca_dimension': 128,
                       'storage': 'postgresql_pgvector', 'pca_model_id': self.model_id,
                       'config_id': self.fingerprint, 'feature_weights': dict(self.config.weights)}
        return {'metric': selected, 'fallback_used': selected != metric, 'matches': matches}

    def stats(self):
        return dict(self._stats)
