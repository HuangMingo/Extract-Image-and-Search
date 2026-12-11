"""Tune existing raw cosine/L2 fusion; never modify database or active config.

All images are queries. Self matches and exact decoded-image duplicates are
excluded. Labels define relevance; class-macro Precision@5 is the objective.
This is tuning on the full dataset, not a held-out accuracy estimate.
Requires numba, as does the existing grid_search_weights.py utility.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
from numba import set_num_threads
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.grid_search_weights import evaluate_grid, load_dataset, simplex_grid
from app.search.config import DEFAULT_CONFIG, FEATURE_ORDER
from app.search.pca import fit_pca, transform_with_pca
from app.search.postgres import PostgresSearchIndex


def duplicate_exclusions(rows):
    digests = []
    for row in rows:
        with Image.open(ROOT / row['image_path']) as im:
            image = im.convert('RGBA')
            h = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        digests.append(h)
    digests = np.array(digests)
    excluded = digests[:, None] == digests[None, :]
    duplicate_groups = [[rows[i]['id'] for i in np.flatnonzero(digests == key)]
                        for key in sorted(set(digests)) if np.count_nonzero(digests == key) > 1]
    return excluded, duplicate_groups


def refine_candidates(coarse, metrics, baseline, seeds=20, radius=3):
    order = np.lexsort((np.arange(len(coarse)), np.linalg.norm(coarse-baseline, axis=1), -metrics))
    offsets = np.array([(*x, -sum(x)) for x in itertools.product(range(-radius, radius+1), repeat=4)
                        if abs(sum(x)) <= radius])
    candidates = []
    for center in coarse[order[:seeds]]:
        values = np.rint(center * 100).astype(int)[None, :] + offsets
        candidates.append(values[(values >= 0).all(axis=1)] / 100.0)
    return np.unique(np.vstack(candidates), axis=0)


def metrics_and_neighbors(scores, weights, labels, excluded, groups, metric):
    # Match the deployed PCA tie break by refitting PCA for these weights.
    combined = np.concatenate([np.sqrt(w)*groups[name] for name, w in zip(FEATURE_ORDER, weights)], axis=1).astype(np.float32)
    mean, axes = fit_pca(combined, target_pca_dim=128)
    pca = transform_with_pca(combined, mean, axes).astype(np.float64)
    if metric == 'cosine':
        norms = np.linalg.norm(pca, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError('PCA cosine has a zero-norm gallery/query vector.')
        normalized = pca / norms
        distances = 1 - np.clip(normalized @ normalized.T, -1, 1)
    else:
        norms = np.sum(pca*pca, axis=1)
        distances = np.sqrt(np.maximum(norms[:, None]+norms[None, :]-2*pca@pca.T, 0))
    fused = np.einsum('ijk,k->ij', scores, weights, optimize=True)
    fused[excluded] = -np.inf
    ids = np.arange(len(labels))
    neighbors = np.array([np.lexsort((ids, distances[q], -fused[q]))[:5] for q in ids])
    relevance = labels[neighbors] == labels[:, None]
    per_query = relevance.mean(axis=1)
    per_class = {name: float(per_query[labels == name].mean()) for name in sorted(set(labels))}
    return {'macro_p_at_5': float(np.mean(list(per_class.values()))),
            'micro_p_at_5': float(per_query.mean()),
            'accuracy_at_1': float(relevance[:, 0].mean()),
            'hit_at_5': float(relevance.any(axis=1).mean()),
            'per_class': per_class}, neighbors, per_query


def run(output, threads=4):
    started = time.perf_counter()
    set_num_threads(threads)
    rows, groups, digest = load_dataset()
    active = PostgresSearchIndex()
    baseline = np.array([active.config.weight_map[n] for n in FEATURE_ORDER])
    labels = np.array([r['class_name'] for r in rows])
    names, encoded = np.unique(labels, return_inverse=True)
    counts = np.bincount(encoded)
    query_weights = 1.0/(len(names)*counts[encoded])
    excluded, duplicate_groups = duplicate_exclusions(rows)
    if np.any((~excluded).sum(axis=1) < 5):
        raise ValueError('Not enough nonduplicate gallery images.')
    coarse = np.unique(np.vstack([simplex_grid(20), baseline]), axis=0)
    random = np.random.default_rng(20261210).dirichlet(np.ones(5), size=5000)
    output.mkdir(parents=True, exist_ok=True)
    report = {'images': len(rows), 'classes': len(names), 'dataset_sha256': digest,
              'active_config_id': active.fingerprint, 'baseline_weights': dict(zip(FEATURE_ORDER, baseline.tolist())),
              'objective': 'class-macro Precision@5; higher is better',
              'protocol': 'Every image queried once against all other images. Self ID and exact decoded RGBA duplicates excluded; no filtering by class.',
              'duplicate_groups_excluded': duplicate_groups,
              'search': 'Exhaustive 0.05 simplex grid; local 0.01 grid within +/-0.03 around 20 strongest coarse candidates; 5000 seeded Dirichlet candidates; up to six additional 0.01-grid neighborhoods around the strongest lattice candidate, stopping when none improves.',
              'normalization': 'Existing L2-normalized feature groups; raw per-group scores; no score Z-score.',
              'limitations': 'Selected and evaluated on the same full labeled dataset, not an independent test score. Near-duplicate images may remain. Best among evaluated weights, not proof of a continuous global optimum.',
              'deployment': 'Calculation only. Active config, database and PCA files are unchanged.', 'results': {}}
    per_class_rows = []
    for metric in ('cosine', 'euclidean'):
        scores = np.empty((len(rows), len(rows), 5), dtype=np.float64)
        for gi, name in enumerate(FEATURE_ORDER):
            dots = groups[name] @ groups[name].T
            if metric == 'cosine':
                scores[:, :, gi] = np.clip(dots, 0, 1)
            else:
                norms = np.sum(groups[name]*groups[name], axis=1)
                distances = np.sqrt(np.maximum(norms[:, None]+norms[None, :]-2*dots, 0))
                scores[:, :, gi] = 1/(1+distances)
        # All candidates sum to one, so this prevents duplicate images ranking.
        scores[excluded] = -1e6
        def evaluate(candidates, stage):
            chunks = []
            for start in range(0, len(candidates), 1000):
                chunks.append(evaluate_grid(scores, candidates[start:start+1000], encoded, query_weights))
                print(f'[{metric}/{stage}] {min(start+1000,len(candidates))}/{len(candidates)}; best={max(float(x.max()) for x in chunks):.6f}', flush=True)
            return np.concatenate(chunks)
        coarse_scores = evaluate(coarse, 'coarse')
        refine = refine_candidates(coarse, coarse_scores, baseline)
        extra = np.unique(np.vstack([refine, random]), axis=0)
        extra_scores = evaluate(extra, 'refine-random')
        candidates = np.vstack([coarse, extra])
        values = np.concatenate([coarse_scores, extra_scores])
        for round_number in range(6):
            lattice = np.isclose(candidates*100, np.rint(candidates*100), atol=1e-10).all(axis=1)
            eligible = np.flatnonzero(lattice)
            center = eligible[np.argmax(values[eligible])]
            local = refine_candidates(candidates[center:center+1], values[center:center+1], baseline, seeds=1)
            seen = {tuple(np.rint(w*100).astype(int)) for w in candidates[lattice]}
            local = np.array([w for w in local if tuple(np.rint(w*100).astype(int)) not in seen])
            if len(local) == 0:
                break
            local_values = evaluate(local, f'local-{round_number+1}')
            previous = float(values.max())
            candidates = np.vstack([candidates, local])
            values = np.concatenate([values, local_values])
            if float(local_values.max()) <= previous + 1e-12:
                break
        order = np.lexsort((np.arange(len(candidates)), np.linalg.norm(candidates-baseline, axis=1), -values))
        best = candidates[order[0]]
        base_result, _, _ = metrics_and_neighbors(scores, baseline, labels, excluded, groups, metric)
        best_result, neighbors, per_query = metrics_and_neighbors(scores, best, labels, excluded, groups, metric)
        if not np.isclose(best_result['macro_p_at_5'], values[order[0]], atol=1e-10):
            raise ValueError('PCA tie-break changed objective; inspect tied candidate rankings.')
        config = replace(active.config, weights=tuple(zip(FEATURE_ORDER, best.tolist())))
        result = {'candidates_evaluated': len(candidates),
                  'best_weights': dict(config.weights), 'proposed_config_id': config.fingerprint,
                  'baseline': base_result, 'best': best_result}
        report['results'][metric] = result
        with (output/f'{metric}_candidates.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.writer(stream); writer.writerow([*FEATURE_ORDER,'macro_p_at_5'])
            writer.writerows([*candidates[i], values[i]] for i in order)
        with (output/f'{metric}_per_query.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.writer(stream); writer.writerow(['image_id','image_path','class','p_at_5','top5_ids'])
            writer.writerows([rows[i]['id'],rows[i]['image_path'],labels[i],per_query[i],
                              '|'.join(str(rows[j]['id']) for j in neighbors[i])] for i in range(len(rows)))
        for name in names:
            per_class_rows.append([metric,name,int(np.sum(labels==name)),base_result['per_class'][name],best_result['per_class'][name]])
        print(json.dumps({'metric':metric,**result},ensure_ascii=False),flush=True)
        (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    report['recommended_metric'] = max(report['results'], key=lambda m: report['results'][m]['best']['macro_p_at_5'])
    report['elapsed_seconds'] = round(time.perf_counter()-started,3)
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    with (output/'per_class.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream); writer.writerow(['metric','class','images','baseline_p_at_5','best_p_at_5']); writer.writerows(per_class_rows)
    print('REPORT:',output/'report.json',flush=True)
    return report


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'output/weight_optimization')
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    run(args.output,args.threads)
