"""Describe the locked ranker on previously studied images, without retuning it."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import joblib
import numpy as np
import alpr
from optimize_ranking import load_cached, manual_score, features, ranker_scores
from run_experiments import similarity, write_json, write_csv

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/optimization_v2'


def rows(records,name,ranker,dims):
    result=[]
    for r in records:
        items=r['candidates']; selected=None
        if items:
            if name=='original_manual':score=[manual_score(c) for c in items]
            else:score=ranker_scores(name,ranker['models'][name],ranker['scaler'],features(r,dims[r['stem']]))
            selected=items[int(np.argmax(score))]
        iou=alpr.overlap_iou(r['actual_box'],selected['box']) if selected else 0.
        text=selected['text'] if selected else ''
        result.append({'file':r['stem']+'.jpg','localized':int(iou>=.5),'exact':int(iou>=.5 and text==r['actual']),
                       'iou':iou,'char_similarity':similarity(text,r['actual']),'actual':r['actual'],'predicted':text,
                       'predicted_box':selected['box'] if selected else None,
                       'any_exact':int(any(alpr.overlap_iou(r['actual_box'],c['box'])>=.5 and c['text']==r['actual'] for c in items)),
                       'any_location':int(any(alpr.overlap_iou(r['actual_box'],c['box'])>=.5 for c in items))})
    return result


def describe(rows):
    return {'images':len(rows),'localized':sum(r['localized'] for r in rows),'exact':sum(r['exact'] for r in rows),
            'mean_similarity':float(np.mean([r['char_similarity'] for r in rows])),
            'matched_but_not_exact':sum(r['localized'] and not r['exact'] for r in rows),
            'proposal_exists_but_missed':sum(r['any_location'] and not r['localized'] for r in rows),
            'no_matching_proposal':sum(not r['any_location'] for r in rows),
            'exact_candidate_not_chosen':sum(r['any_exact'] and not r['exact'] for r in rows)}


def main():
    ranker=joblib.load(ROOT/'models/optimization_v2/rankers.joblib');name=ranker['selected'];
    assert name==json.loads((OUT/'selection.json').read_text())['selected_for_validation']['ranker']
    dims={k:(v['width'],v['height']) for k,v in json.loads((ROOT/'results/experiments/dataset_audit.json').read_text())['images'].items()}
    results={}
    for split in ('validation','test'):
        recs=load_cached(f'{split}__saved40_C0.1__raw_p04__h0.3.json')
        before=rows(recs,'original_manual',ranker,dims);after=rows(recs,name,ranker,dims)
        folder=OUT/('validation_diagnostic' if split=='validation' else 'previous_test_diagnostic')
        write_csv(folder/'baseline_predictions.csv',before);write_csv(folder/'ranker_predictions.csv',after)
        pair={'both_exact':sum(a['exact'] and b['exact'] for a,b in zip(before,after)),
              'improved':sum((not a['exact']) and b['exact'] for a,b in zip(before,after)),
              'regressed':sum(a['exact'] and not b['exact'] for a,b in zip(before,after)),
              'both_incorrect':sum((not a['exact']) and (not b['exact']) for a,b in zip(before,after))}
        oracle_run='E02_val_raw_p04' if split=='validation' else 'E06_test_oracle_raw'
        with (ROOT/'results/experiments/runs'/oracle_run/'predictions.csv').open(encoding='utf-8',newline='') as f:
            oracle={r['file']:int(r['ocr_only_exact']) for r in csv.DictReader(f)}
        diagnostic={'baseline':describe(before),'selected_ranker':describe(after),'paired_exact_match':pair,
                    'gt_crop_ocr_successes':sum(oracle.values()),
                    'gt_crop_correct_when_no_exact_proposal':sum(oracle[r['file']] and not r['any_exact'] for r in after),
                    'no_exact_proposal_even_with_gt_crop_failure':sum((not oracle[r['file']]) and not r['any_exact'] for r in after),
                    'note':('Validation used for development; not independent.' if split=='validation' else 'Previously examined 40-image test; retrospective diagnostic only, not a fresh test. No model or setting changes based on these results.')}
        write_json(folder/'diagnostics.json',diagnostic);results[split]=diagnostic
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
