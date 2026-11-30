"""Compare three candidate-ranking model families on the fixed V3 candidate pool.

All classifiers see the same 80 out-of-fold training-image records and the same
30 development images. This stage never loads or predicts on reserve images.
Select and save a model before the separate fresh-test evaluation is allowed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import alpr
import prepare_data
from optimize_boxes import available_items, extended_features
from optimize_ranking import FEATURES
from run_experiments import get_environment, similarity, timestamp, write_csv, write_json

ROOT = Path(__file__).resolve().parent
BOX_RESULTS = ROOT / 'results/box_refinement'
BASE_PIPELINE = ROOT / 'models/box_refinement/pipeline.joblib'
DEFAULT_OUTPUT = ROOT / 'results/model_exploration'
DEFAULT_MODEL = ROOT / 'models/model_exploration/final_ranker.joblib'
TRAIN_CACHE = BOX_RESULTS / 'training_oof_crop_options.json'
VALIDATION_CACHE = BOX_RESULTS / 'validation_crop_options.json'
DATASET_AUDIT = ROOT / 'results/experiments/dataset_audit.json'
MODE = 'union_both'
REFERENCE = 'histgb_leaves07'
SEED = 42
FEATURE_NAMES = [*FEATURES, 'is_soft_refinement', 'is_full_refinement',
                 'anchor_iou', 'log_width_change', 'log_height_change',
                 'relative_center_x_change', 'relative_center_y_change',
                 'anchor_ocr_confidence', 'ocr_confidence_change',
                 'same_anchor_text', 'text_length_change',
                 'other_parent_text_support', 'same_parent_text_support',
                 'parent_ocr_confidence_gap']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log(out, message):
    line = f'[{timestamp()}] {message}'
    print(line, flush=True)
    with (out / 'progress_log.md').open('a', encoding='utf-8') as f:
        f.write('- ' + line + '\n')


def input_hashes():
    paths = [ROOT / 'manifest_expanded.json', ROOT / 'models/plate_hog_svm.npz',
             BASE_PIPELINE, TRAIN_CACHE, VALIDATION_CACHE, DATASET_AUDIT]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}


def grid():
    # Place the existing V3 configuration first so that a complete tie retains it.
    yield REFERENCE, 'HistGradientBoosting', {'max_leaf_nodes': 7, 'learning_rate': .1}
    for c in (.1, .5, 1.):
        yield 'logistic_C' + str(c).replace('.', 'p'), 'LogisticRegression', {'C': c}
    for trees in (50, 100, 200):
        for depth in (4, 8, 12):
            yield (f'random_forest_n{trees:03d}_depth{depth:02d}', 'RandomForest',
                   {'n_estimators': trees, 'max_depth': depth})
    for leaves in (5, 15):
        yield f'histgb_leaves{leaves:02d}', 'HistGradientBoosting', {'max_leaf_nodes': leaves, 'learning_rate': .1}


def effective_parameters(family, params):
    if family == 'LogisticRegression':
        return {'max_iter': 1000, 'class_weight': 'balanced', 'random_state': SEED, **params}
    if family == 'RandomForest':
        return {'min_samples_leaf': 5, 'max_features': 'sqrt', 'class_weight': 'balanced',
                'n_jobs': 2, 'random_state': SEED, **params}
    return {'max_iter': 90, 'min_samples_leaf': 15, 'l2_regularization': 2.,
            'class_weight': 'balanced', 'random_state': SEED, **params}


def prepare_records(records):
    prepared = []
    for record in records:
        items = available_items(record['options'], MODE)
        x = extended_features(items, record['dims']) if items else np.empty((0, len(FEATURE_NAMES)))
        y = np.array([int(alpr.overlap_iou(record['actual_box'], c['box']) >= .5
                          and c['text'] == record['actual']) for c in items], dtype=int)
        if x.shape != (len(items), len(FEATURE_NAMES)) or not np.isfinite(x).all():
            raise ValueError(f'Unexpected features for {record["stem"]}: {x.shape}')
        prepared.append({'record': record, 'items': items, 'X': x, 'y': y})
    return prepared


def train_matrix(prepared):
    nonempty = [r for r in prepared if len(r['y'])]
    x = np.concatenate([r['X'] for r in nonempty])
    y = np.concatenate([r['y'] for r in nonempty])
    # As in V3, each source image has equal total sample weight.
    weights = np.concatenate([np.full(len(r['y']), 1 / len(r['y'])) for r in nonempty])
    weights *= len(y) / len(prepared)
    return x, y, weights


def fit_model(family, params, x, y, weights):
    effective = effective_parameters(family, params)
    model = {'mode': MODE, 'kind': family, 'training_candidates': len(y),
             'exact_candidates': int(y.sum())}
    if family == 'LogisticRegression':
        scaler = StandardScaler().fit(x)
        estimator = LogisticRegression(**effective)
        estimator.fit(scaler.transform(x), y, sample_weight=weights)
        model['scaler'] = scaler
    elif family == 'RandomForest':
        estimator = RandomForestClassifier(**effective).fit(x, y, sample_weight=weights)
    else:
        estimator = HistGradientBoostingClassifier(**effective).fit(x, y, sample_weight=weights)
    model['estimator'] = estimator
    return model


def score_model(model, x):
    if not len(x):
        return np.empty(0, dtype=float)
    if 'scaler' in model:
        x = model['scaler'].transform(x)
    return model['estimator'].predict_proba(x)[:, 1]


def evaluate(model, prepared):
    rows, candidate_y, candidate_scores = [], [], []
    ranking_seconds = []
    for r in prepared:
        record, items = r['record'], r['items']
        t = time.perf_counter()
        scores = score_model(model, r['X'])
        index = int(np.argmax(scores)) if len(scores) else None
        ranking_seconds.append(time.perf_counter() - t)
        candidate_y.extend(r['y'].tolist())
        candidate_scores.extend(scores.tolist())
        c = items[index] if index is not None else None
        iou = alpr.overlap_iou(record['actual_box'], c['box']) if c else 0.
        text = c['text'] if c else ''
        rows.append({'file': record['stem']+'.jpg', 'actual': record['actual'],
                     'actual_box': record['actual_box'], 'predicted': text,
                     'predicted_box': c['box'] if c else None,
                     'anchor_box': c['anchor_box'] if c else None,
                     'variant': c['variant'] if c else None,
                     'candidates': len(items), 'iou': iou, 'localized': int(iou >= .5),
                     'exact': int(iou >= .5 and text == record['actual']),
                     'char_similarity': similarity(text, record['actual']),
                     'rank_score': float(scores[index]) if c else None,
                     'any_exact_candidate': int(r['y'].any()),
                     'any_localized_candidate': int(any(alpr.overlap_iou(record['actual_box'], q['box']) >= .5 for q in items))})
    n = len(rows)
    exact, loc = sum(a['exact'] for a in rows), sum(a['localized'] for a in rows)
    y, s = np.asarray(candidate_y), np.asarray(candidate_scores)
    pred = s >= .5
    result = {'images': n, 'localized': loc, 'exact': exact,
              'localization_accuracy': loc/n, 'exact_accuracy': exact/n,
              'mean_selected_iou': float(np.mean([a['iou'] for a in rows])),
              'mean_char_similarity': float(np.mean([a['char_similarity'] for a in rows])),
              'candidate_count': len(y), 'positive_candidates': int(y.sum()),
              'candidate_precision_at_0_5': float(precision_score(y, pred, zero_division=0)),
              'candidate_recall_at_0_5': float(recall_score(y, pred, zero_division=0)),
              'candidate_f1_at_0_5': float(f1_score(y, pred, zero_division=0)),
              'candidate_average_precision': float(average_precision_score(y, s)),
              'candidate_roc_auc': float(roc_auc_score(y, s)),
              'mean_cached_ranking_seconds': float(np.mean(ranking_seconds))}
    return result, rows


def selection_key(r):
    return (r['exact'], r['localized'], r['mean_char_similarity'])


def check_v3_reproduction(rows):
    path = BOX_RESULTS / 'runs/union_both_boosted/predictions.csv'
    with path.open(newline='', encoding='utf-8') as f:
        expected = {r['file']: r for r in csv.DictReader(f)}
    assert len(expected) == len(rows) == 30
    matches = 0
    for row in rows:
        ref = expected[row['file']]
        predicted_box = list(row['predicted_box']) if row['predicted_box'] else None
        ref_box = json.loads(ref['predicted_box']) if ref['predicted_box'] else None
        matches += int(row['predicted'] == ref['predicted'] and predicted_box == ref_box)
    assert matches == 30, f'Refitted V3 reference differs on {30-matches} validation images.'
    return matches


def reserve_plan(manifest):
    # Use the earlier split audit only; do not open fresh images or labels here.
    audit = json.loads(DATASET_AUDIT.read_text(encoding='utf-8'))
    assert audit['source_commit'] == manifest['source_commit']
    excluded = set()
    for field in ('cross_split_matching_label_groups', 'cross_split_identical_image_groups'):
        for group in audit[field]:
            if any(split != 'reserve' for split, _ in group):
                excluded.update(stem for split, stem in group if split == 'reserve')
    ids = [s for s in manifest['reserve'] if s not in excluded]
    assert len(ids) == 15 and len(excluded) == 7
    return {'source_manifest': 'manifest_expanded.json', 'eligible': ids,
            'excluded_matching_active_partition': [s for s in manifest['reserve'] if s in excluded],
            'selection_rule': 'All reserve images with no audited image/label overlap with any active partition; keep manifest order.',
            'status': 'No reserve inference in model exploration.'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument('--model-output', type=Path, default=DEFAULT_MODEL)
    args = ap.parse_args()
    out, model_path = args.output_dir.resolve(), args.model_output.resolve()
    if out.exists() and any(out.iterdir()):
        ap.error('Output directory is not empty; choose a new directory to preserve the experiment.')
    if model_path.exists():
        ap.error('Model output already exists; choose a different path.')
    out.mkdir(parents=True, exist_ok=True)
    hashes = input_hashes()
    write_json(out/'environment.json', get_environment())
    manifest = prepare_data.load_manifest()
    train = json.loads(TRAIN_CACHE.read_text(encoding='utf-8'))
    valid = json.loads(VALIDATION_CACHE.read_text(encoding='utf-8'))
    assert [r['stem'] for r in train] == manifest['train'][40:]
    assert [r['stem'] for r in valid] == manifest['validation']
    assert not set(manifest['train']) & set(manifest['validation'])
    train_data, valid_data = prepare_records(train), prepare_records(valid)
    x, y, w = train_matrix(train_data)
    assert x.shape == (1905, 33) and int(y.sum()) == 227
    write_json(out/'training_profile.json', {'training_images': len(train), 'validation_images': len(valid),
        'training_candidates': len(y), 'positive_candidates': int(y.sum()), 'features': FEATURE_NAMES,
        'validation_candidates': sum(len(r['y']) for r in valid_data),
        'validation_positive_candidates': sum(int(r['y'].sum()) for r in valid_data),
        'validation_exact_candidate_ceiling': sum(int(r['y'].any()) for r in valid_data),
        'weighting': 'Equal total sample weight per training image; balanced class weights.',
        'source': 'V3 training out-of-fold refined crops and fixed validation crop alternatives', 'input_sha256': hashes})
    configs = list(grid())
    write_json(out/'search_plan.json', {'grid': [{'configuration': name, 'family': family, 'varied': params,
        'effective': effective_parameters(family, params)} for name, family, params in configs],
        'selection_metric': 'Full exact recognition, then localization count, then mean character similarity; complete tie keeps earlier configuration (V3 first).',
        'reserve': reserve_plan(manifest)})
    log(out, f'Start fixed-pool model exploration: {len(train)} training images, {len(y)} candidates, {int(y.sum())} positives; {len(valid)} validation images; {len(configs)} configurations.')
    summary, best_model, best = [], None, None
    with threadpool_limits(limits=2):
        for name, family, params in configs:
            started = time.perf_counter()
            model = fit_model(family, params, x, y, w)
            train_seconds = time.perf_counter()-started
            metric, rows = evaluate(model, valid_data)
            row = {'configuration': name, 'family': family, 'parameters': params,
                   'training_seconds': train_seconds, **metric}
            if name == REFERENCE:
                matches = check_v3_reproduction(rows)
                log(out, f'V3 reference refit reproduces all {matches} saved validation boxes/texts.')
            write_csv(out/'runs'/name/'predictions.csv', rows)
            write_json(out/'runs'/name/'metrics.json', row)
            summary.append(row)
            if best is None or selection_key(row) > selection_key(best):
                best, best_model = row, model
            log(out, f'{name}: validation exact {row["exact"]}/30, localization {row["localized"]}/30, mean IoU {row["mean_selected_iou"]:.3f}, candidate AP {row["candidate_average_precision"]:.3f}.')
    family_best = [max((r for r in summary if r['family'] == f), key=selection_key)
                   for f in ('LogisticRegression', 'RandomForest', 'HistGradientBoosting')]
    write_csv(out/'validation_grid.csv', summary)
    write_json(out/'validation_grid.json', summary)
    write_csv(out/'family_best.csv', family_best)
    write_json(out/'family_best.json', family_best)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    package = {'schema': 1, 'configuration': best['configuration'], 'family': best['family'],
               'parameters': best['parameters'], 'ranking_model': best_model,
               'feature_names': FEATURE_NAMES, 'base_pipeline_sha256': hashes['models/box_refinement/pipeline.joblib'],
               'detector_sha256': hashes['models/plate_hog_svm.npz'], 'input_sha256': hashes}
    joblib.dump(package, model_path, compress=3)
    lock = {'locked_at': timestamp(), 'selected': best, 'family_best': family_best,
            'reference_v3': next(r for r in summary if r['configuration'] == REFERENCE),
            'ranker_sha256': sha256(model_path), 'input_sha256': hashes,
            'selection_rule': 'Maximize validation exact count, then localization count, then character similarity; V3 preferred on a complete tie.',
            'fresh_test': reserve_plan(manifest), 'reserve_inference_performed': False}
    write_json(out/'selection.json', lock)
    log(out, f'LOCKED: {best["configuration"]} ({best["exact"]}/30 exact; {best["localized"]}/30 localized). Model and reserve list frozen; no reserve inference.')


if __name__ == '__main__':
    main()
