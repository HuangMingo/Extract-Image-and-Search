"""Exhaustive nonnegative weight search, class-macro leave-one-out Precision@5.

Z-score is applied to each query's per-group similarity distribution over the
gallery after excluding its own image ID. These are tuning-set measurements,
not an independent estimate of generalization performance.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import psycopg
from psycopg import sql
from numba import njit, prange, set_num_threads

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.search.config import DEFAULT_CONFIG, FEATURE_DIMS, FEATURE_ORDER, FEATURE_DB_COLUMNS
from app.search.postgres import connect_database
from app.search.scoring import zscore_scores


def simplex_grid(units):
    if units < 1:
        raise ValueError('Grid resolution must be positive.')
    return np.asarray([(a, b, c, d, units-a-b-c-d)
                       for a in range(units+1) for b in range(units-a+1)
                       for c in range(units-a-b+1) for d in range(units-a-b-c+1)], dtype=np.float64) / units


@njit(parallel=True, cache=True)
def evaluate_grid(similarities, weights, labels, query_weights, top_k=5):
    """Streaming exact Top-K with ID-order tie breaking; diagonal never ranks."""
    n = len(labels)
    metrics = np.zeros(len(weights), dtype=np.float64)
    for wi in prange(len(weights)):
        value = 0.0
        for query in range(n):
            top_scores = np.full(top_k, -np.inf)
            top_ids = np.full(top_k, n)
            for gallery in range(n):
                if gallery == query:
                    continue
                score = 0.0
                for group in range(5):
                    score += weights[wi, group] * similarities[query, gallery, group]
                if score > top_scores[-1] or (score == top_scores[-1] and gallery < top_ids[-1]):
                    position = top_k - 1
                    while position > 0 and (score > top_scores[position-1] or
                            (score == top_scores[position-1] and gallery < top_ids[position-1])):
                        top_scores[position] = top_scores[position-1]
                        top_ids[position] = top_ids[position-1]
                        position -= 1
                    top_scores[position] = score
                    top_ids[position] = gallery
            hits = 0
            for index in top_ids:
                if labels[index] == labels[query]:
                    hits += 1
            value += query_weights[query] * hits / top_k
        metrics[wi] = value
    return metrics


def query_results(similarities, weights, labels, paths, *, pca_distances=None):
    combined = np.einsum('ijk,k->ij', similarities, weights, optimize=True)
    np.fill_diagonal(combined, -np.inf)
    ids = np.arange(len(labels))
    neighbors = np.empty((len(labels), 5), dtype=int)
    for q in range(len(labels)):
        if pca_distances is None:
            neighbors[q] = np.lexsort((ids, -combined[q]))[:5]
        else:
            neighbors[q] = np.lexsort((ids, pca_distances[q], -combined[q]))[:5]
    per_query = (labels[neighbors] == labels[:, None]).mean(axis=1)
    class_names = sorted(set(labels.tolist()))
    per_class = {name: float(per_query[labels == name].mean()) for name in class_names}
    return {'macro_p_at_5': float(np.mean(list(per_class.values()))),
            'micro_p_at_5': float(per_query.mean()), 'per_class': per_class}, neighbors, per_query


def load_dataset():
    fields = sql.SQL(',').join(sql.SQL('{}::text AS {}').format(sql.Identifier(FEATURE_DB_COLUMNS[n]), sql.Identifier(n))
                              for n in FEATURE_ORDER)
    with connect_database() as connection:
        with connection.cursor(row_factory=psycopg.rows.dict_row) as cursor:
            cursor.execute(sql.SQL('SELECT id,image_path,class_name,{fields},pca_model_id,metadata FROM public.animal ORDER BY id').format(fields=fields))
            rows = cursor.fetchall()
    if len(rows) != 583 or len({row['class_name'] for row in rows}) != 16:
        raise ValueError('Expected the authorized dataset of 583 images in 16 classes.')
    if any(not row['class_name'] for row in rows):
        raise ValueError('Every image needs a class label for macro P@5.')
    if len({row['pca_model_id'] for row in rows}) != 1:
        raise ValueError('Dataset contains mixed PCA versions.')
    groups = {}
    digest = hashlib.sha256()
    for name, dimension in FEATURE_DIMS.items():
        group = np.stack([np.fromstring(row[name].strip('[]'), sep=',', dtype=np.float64) for row in rows])
        if group.shape != (583, dimension) or not np.isfinite(group).all():
            raise ValueError(f'Invalid feature group {name}')
        norms = np.linalg.norm(group, axis=1, keepdims=True)
        if not np.allclose(norms, 1.0, atol=1e-5):
            raise ValueError(f'{name} is not L2-normalized')
        groups[name] = group / norms
        digest.update(group.tobytes())
    digest.update(json.dumps([(r['id'],r['image_path'],r['class_name']) for r in rows]).encode())
    return rows, groups, digest.hexdigest()


def build_similarities(groups):
    count = len(next(iter(groups.values())))
    raw = np.empty((count, count, 5), dtype=np.float64)
    standardized = np.empty_like(raw)
    for gi, name in enumerate(FEATURE_ORDER):
        scores = np.clip(groups[name] @ groups[name].T, 0.0, 1.0)
        raw[:, :, gi] = scores
        for query in range(count):
            mask = np.arange(count) != query
            standardized[query, mask, gi] = zscore_scores(scores[query, mask])
            standardized[query, query, gi] = 0.0  # Excluded from every ranking.
    return raw, standardized


def run(units=20, output=None):
    output = output or ROOT / 'output/grid_search'
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rows, groups, digest = load_dataset()
    labels = np.array([row['class_name'] for row in rows])
    paths = np.array([row['image_path'] for row in rows])
    _, encoded = np.unique(labels, return_inverse=True)
    counts = np.bincount(encoded)
    query_weights = 1.0 / (len(counts) * counts[encoded])
    raw, standardized = build_similarities(groups)
    old_weights = np.array([DEFAULT_CONFIG.weight_map[n] for n in FEATURE_ORDER])
    baseline, _, _ = query_results(raw, old_weights, labels, paths)
    zscore_only, _, _ = query_results(standardized, old_weights, labels, paths)
    candidates = simplex_grid(units)
    # The current weights are included even when outside the regular grid.
    candidates = np.unique(np.vstack([candidates, old_weights]), axis=0)
    print(f'[GRID] {len(rows)} images, {len(counts)} classes, {len(candidates)} candidates, step={1/units:g}', flush=True)
    print(f'[BASELINE] macro P@5 raw={baseline["macro_p_at_5"]:.6f}; Z-score/current weights={zscore_only["macro_p_at_5"]:.6f}', flush=True)
    metrics = []
    for start in range(0, len(candidates), 250):
        values = evaluate_grid(standardized, candidates[start:start+250], encoded, query_weights)
        metrics.extend(values.tolist())
        end = min(start+250, len(candidates))
        print(f'[GRID] {end}/{len(candidates)}, best macro P@5={max(metrics):.6f}', flush=True)
        np.savez_compressed(output / 'checkpoint.npz', weights=candidates[:end], macro_p_at_5=metrics)
    metrics = np.array(metrics)
    # Deterministic tie break: closest to starting weights, then grid order.
    order = np.lexsort((np.arange(len(candidates)), np.linalg.norm(candidates-old_weights, axis=1), -metrics))
    best = candidates[order[0]]
    best_result, neighbors, per_query = query_results(standardized, best, labels, paths)
    if not np.isclose(best_result['macro_p_at_5'], metrics[order[0]], atol=1e-10):
        raise ValueError('Independent Top-K evaluation does not match accelerated grid search.')
    report = {'images': len(rows), 'classes': len(counts), 'k': 5, 'metric': 'cosine',
              'normalization': 'query-wise per-group score Z-score, ddof=0; self ID excluded',
              'feature_normalization': 'unchanged L2', 'grid_step': 1/units,
              'grid_candidates': len(candidates), 'feature_order': list(FEATURE_ORDER),
              'dataset_sha256': digest, 'baseline_weights': dict(zip(FEATURE_ORDER, old_weights.tolist())),
              'best_weights': dict(zip(FEATURE_ORDER, best.tolist())),
              'baseline': baseline, 'zscore_current_weights': zscore_only, 'best': best_result,
              'protocol': 'All 583 images queried once; own ID excluded; macro averages class P@5 equally. Other duplicate images remain in the gallery.',
              'limitation': 'Weights selected and evaluated on the same labeled dataset; this is a tuning score, not held-out performance.',
              'tie_break': 'Image ID ascending for equal fused scores; PCA tie-break is not part of this weight-only evaluation.',
              'elapsed_seconds': round(time.perf_counter()-started, 3)}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    with (output / 'grid_results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow([*FEATURE_ORDER, 'macro_p_at_5'])
        writer.writerows([*candidates[i], metrics[i]] for i in order)
    with (output / 'per_query.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['image_id','image_path','class','p_at_5','top5_image_ids'])
        writer.writerows([rows[i]['id'], paths[i], labels[i], per_query[i],
                          '|'.join(str(rows[j]['id']) for j in neighbors[i])] for i in range(len(rows)))
    with (output / 'per_class.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['class','images','raw_baseline_p_at_5','zscore_old_weights_p_at_5','zscore_best_weights_p_at_5'])
        writer.writerows([name, int(np.sum(labels==name)), baseline['per_class'][name],
                          zscore_only['per_class'][name], best_result['per_class'][name]] for name in sorted(set(labels)))
    np.savez_compressed(output / 'evaluation_cache.npz', raw=raw, zscore=standardized,
                        labels=labels, paths=paths, weights=best,
                        ids=np.array([r['id'] for r in rows]), **groups)
    print(json.dumps({'best_weights': report['best_weights'], 'best': best_result,
                      'elapsed_seconds': report['elapsed_seconds']}, ensure_ascii=False), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--units', type=int, default=20, help='20 = exhaustive simplex grid with 0.05 step')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    set_num_threads(args.threads)
    run(args.units)
