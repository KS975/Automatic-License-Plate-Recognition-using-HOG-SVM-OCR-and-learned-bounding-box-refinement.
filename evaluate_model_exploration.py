"""Verify the selected full pipeline, then evaluate the frozen fresh reserve.

Run validation replay before the fresh test. All 15 eligible reserve images
are evaluated after the ranker is locked, without changing the chosen model.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import alpr
import prepare_data
from compare_rankers import (BASE_PIPELINE, DATASET_AUDIT, DEFAULT_MODEL, DEFAULT_OUTPUT,
                             input_hashes, log, sha256)
from predict_final import load_final_pipeline, predict as predict_final
from predict_ranked import predict as predict_ranked
from predict_refined import predict as predict_refined
from run_experiments import make_ocr, get_environment, similarity, timestamp, write_csv, write_json

VERSIONS = ('V1_manual', 'V2_logistic', 'V3_boosted', 'Selected_ranker')


def read_lock(out, ranker):
    lock_path = out / 'selection.json'
    if not lock_path.is_file():
        raise FileNotFoundError('Run compare_rankers.py first to freeze the model.')
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    if sha256(ranker) != lock['ranker_sha256'] or input_hashes() != lock['input_sha256']:
        raise ValueError('The selected ranker or V3 study inputs differ from the frozen selection.')
    return lock, sha256(lock_path)


def result_row(stem, version, answer, gt, actual, seconds):
    text, box = answer['text'], answer['box']
    iou = alpr.overlap_iou(gt, box) if box is not None else 0.
    return {'file': stem+'.jpg', 'version': version, 'actual': actual,
            'actual_box': gt, 'predicted': text, 'predicted_box': box,
            'iou': iou, 'localized': int(iou >= .5), 'exact': int(iou >= .5 and text == actual),
            'char_similarity': similarity(text, actual), 'seconds': seconds,
            'variant': answer.get('variant', 'original'), 'ocr_score': answer.get('ocr_score'),
            'ranking_score': answer.get('ranking_score')}


def wilson(success, count):
    z = 1.959963984540054
    p = success/count
    center = (p+z*z/(2*count))/(1+z*z/count)
    half = z*math.sqrt(p*(1-p)/count+z*z/(4*count*count))/(1+z*z/count)
    return [max(0., center-half), min(1., center+half)]


def summarize(rows):
    n = len(rows)
    loc, exact = sum(r['localized'] for r in rows), sum(r['exact'] for r in rows)
    return {'images': n, 'localized': loc, 'exact': exact,
            'localization_accuracy': loc/n, 'exact_accuracy': exact/n,
            'exact_among_localized': exact/loc if loc else None,
            'mean_selected_iou': float(np.mean([r['iou'] for r in rows])),
            'mean_char_similarity': float(np.mean([r['char_similarity'] for r in rows])),
            'mean_seconds': float(np.mean([r['seconds'] for r in rows])),
            'median_seconds': float(np.median([r['seconds'] for r in rows])),
            'exact_wilson_95': wilson(exact, n), 'localization_wilson_95': wilson(loc, n)}


def replay(out, ranker, lock, lock_sha):
    if (out/'validation_replay.json').exists():
        raise ValueError('Validation replay already exists in this experiment directory.')
    expected_path = out/'runs'/lock['selected']['configuration']/'predictions.csv'
    with expected_path.open(newline='', encoding='utf-8') as f:
        expected = {r['file']: r for r in csv.DictReader(f)}
    hog, engine, model = alpr.load_detector(), make_ocr(), load_final_pipeline(ranker)
    manifest = prepare_data.load_manifest()
    rows = []
    for i, stem in enumerate(manifest['validation'], 1):
        image, (gt, actual) = alpr.image_for(stem), alpr.annotation(stem)
        start = time.perf_counter()
        answer = predict_final(image, hog, engine, model)
        row = result_row(stem, 'Selected_ranker', answer, gt, actual, time.perf_counter()-start)
        saved = expected[row['file']]
        box = list(row['predicted_box']) if row['predicted_box'] is not None else None
        saved_box = json.loads(saved['predicted_box']) if saved['predicted_box'] else None
        row['matches_cached'] = int(row['predicted'] == saved['predicted'] and box == saved_box)
        rows.append(row)
        if i % 10 == 0:
            log(out, f'Full selected-pipeline validation replay {i}/{len(manifest["validation"])}.')
    matching = sum(r['matches_cached'] for r in rows)
    result = {'selected_configuration': lock['selected']['configuration'], 'lock_sha256': lock_sha,
              'matching_saved_boxes_and_texts': matching, 'passed': matching == len(rows),
              **summarize(rows), 'note': 'Full inference on the development validation split; not an independent test.'}
    write_csv(out/'validation_replay_predictions.csv', rows)
    write_json(out/'validation_replay.json', result)
    if not result['passed']:
        raise RuntimeError('Full inference did not reproduce cached validation; reserve test is blocked.')
    log(out, f'Validation replay passed: {matching}/{len(rows)} boxes and texts reproduce the locked results.')


def verify_fresh_partition(lock):
    manifest = prepare_data.load_manifest()
    audit = json.loads(DATASET_AUDIT.read_text(encoding='utf-8'))
    ids = lock['fresh_test']['eligible']
    assert len(ids) == len(set(ids)) == 15 and set(ids) <= set(manifest['reserve'])
    active = [s for key in ('train', 'validation', 'historical_test', 'test') for s in manifest[key]]
    assert not set(active) & set(ids)
    used = {alpr.annotation(stem)[1] for stem in active}
    seen_labels, seen_hashes = set(), set()
    active_hashes = {audit['images'][s]['sha256'] for s in active}
    for stem in ids:
        label = alpr.annotation(stem)[1]
        digest = sha256(alpr.DATA_DIR/(stem+'.jpg'))
        assert label and label not in used and label not in seen_labels
        assert digest not in active_hashes and digest not in seen_hashes
        assert digest == audit['images'][stem]['sha256'], f'Dataset byte mismatch: {stem}'
        seen_labels.add(label)
        seen_hashes.add(digest)
    return ids


def paired_outcomes(rows, baseline, improved):
    a = {r['file']: r['exact'] for r in rows if r['version'] == baseline}
    b = {r['file']: r['exact'] for r in rows if r['version'] == improved}
    assert a.keys() == b.keys()
    return {'both_correct': sum(a[f] and b[f] for f in a),
            'improved': sum(not a[f] and b[f] for f in a),
            'regressed': sum(a[f] and not b[f] for f in a),
            'both_incorrect': sum(not a[f] and not b[f] for f in a)}


def test_reserve(out, ranker, lock, lock_sha):
    if (out/'fresh_test_comparison.json').exists() or (out/'fresh_test_started.json').exists():
        raise ValueError('Fresh test already started in this directory; preserve the recorded run.')
    previous = json.loads((out/'validation_replay.json').read_text(encoding='utf-8'))
    if not previous['passed'] or previous['lock_sha256'] != lock_sha:
        raise ValueError('A successful replay of the same locked configuration is required first.')
    ids = verify_fresh_partition(lock)
    write_json(out/'fresh_test_started.json', {'started_at': timestamp(), 'lock_sha256': lock_sha,
        'ranker_sha256': lock['ranker_sha256'], 'selected_configuration': lock['selected']['configuration'],
        'files': [s+'.jpg' for s in ids], 'note': 'Model parameters were locked before loading the fresh reserve.'})
    write_json(out/'fresh_test_environment.json', get_environment())
    log(out, 'Begin the locked 15-image fresh test. Seven overlapping-label reserve images excluded by the earlier audit. No model selection uses fresh-test results.')
    hog, engine = alpr.load_detector(), make_ocr()
    v3, final = joblib.load(BASE_PIPELINE), load_final_pipeline(ranker)
    rows = []
    for i, stem in enumerate(ids):
        image, (gt, actual) = alpr.image_for(stem), alpr.annotation(stem)
        functions = {
            'V1_manual': lambda: predict_ranked(image, hog, engine, {'selected': 'original_manual'}),
            'V2_logistic': lambda: predict_ranked(image, hog, engine, v3['v2']),
            'V3_boosted': lambda: predict_refined(image, hog, engine, v3),
            'Selected_ranker': lambda: predict_final(image, hog, engine, final),
        }
        # Rotate order to reduce systematic effects of running one version first.
        shift = i % len(VERSIONS)
        for version in VERSIONS[shift:]+VERSIONS[:shift]:
            start = time.perf_counter()
            answer = functions[version]()
            rows.append(result_row(stem, version, answer, gt, actual, time.perf_counter()-start))
        log(out, f'Fresh test processed {i+1}/{len(ids)} images for all four configurations.')
    summary = [{'version': version, **summarize([r for r in rows if r['version'] == version])}
               for version in VERSIONS]
    final_rows = [r for r in rows if r['version'] == 'Selected_ranker']
    failure = {'no_correct_localization': sum(not r['localized'] for r in final_rows),
               'localized_wrong_text': sum(r['localized'] and not r['exact'] for r in final_rows),
               'exact': sum(r['exact'] for r in final_rows)}
    write_csv(out/'fresh_test_predictions.csv', rows)
    write_csv(out/'fresh_test_summary.csv', summary)
    result = {'completed_at': timestamp(), 'lock_sha256': lock_sha,
              'selected_configuration': lock['selected']['configuration'], 'images': len(ids),
              'results': summary,
              'selected_vs_v1': paired_outcomes(rows, 'V1_manual', 'Selected_ranker'),
              'selected_vs_v3': paired_outcomes(rows, 'V3_boosted', 'Selected_ranker'),
              'selected_outcomes': failure,
              'note': 'All four configurations inferred independently on the same 15 fresh images. Times exclude image loading and model startup. Small sample; not a video benchmark. The older examined 40-image test is a separate historical result.'}
    write_json(out/'fresh_test_comparison.json', result)
    for metric in summary:
        log(out, f'{metric["version"]}: fresh exact {metric["exact"]}/{metric["images"]}; localized {metric["localized"]}/{metric["images"]}; mean CPU {metric["mean_seconds"]:.3f} s/image.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=('validation', 'fresh-test'), required=True)
    ap.add_argument('--results-dir', type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument('--ranker', type=Path, default=DEFAULT_MODEL)
    args = ap.parse_args()
    out, ranker = args.results_dir.resolve(), args.ranker.resolve()
    lock, lock_sha = read_lock(out, ranker)
    with threadpool_limits(limits=2):
        if args.stage == 'validation':
            replay(out, ranker, lock, lock_sha)
        else:
            test_reserve(out, ranker, lock, lock_sha)


if __name__ == '__main__':
    main()
