"""Verify the saved refinement pipeline by freshly inferring only development images."""
from __future__ import annotations
import argparse
import csv
import json
import time
from pathlib import Path

import joblib
import numpy as np

import alpr
import prepare_data
from predict_ranked import predict as predict_v2
from predict_refined import predict as predict_v3, PIPELINE_PATH
from run_experiments import make_ocr, similarity, write_json, write_csv

ROOT=Path(__file__).resolve().parent


def summarize(rows,prefix):
    n=len(rows)
    return {'images':n,'localized':sum(r[prefix+'_localized'] for r in rows),'exact':sum(r[prefix+'_exact'] for r in rows),
            'mean_iou':float(np.mean([r[prefix+'_iou'] for r in rows])),
            'mean_char_similarity':float(np.mean([r[prefix+'_similarity'] for r in rows])),
            'mean_seconds':float(np.mean([r[prefix+'_seconds'] for r in rows])),
            'median_seconds':float(np.median([r[prefix+'_seconds'] for r in rows]))}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pipeline',type=Path,default=PIPELINE_PATH)
    ap.add_argument('--results-dir',type=Path,default=ROOT/'results/box_refinement');args=ap.parse_args()
    bundle=joblib.load(args.pipeline);cfg=bundle['selected_config'];out=args.results_dir
    cached={}
    with (out/'runs'/cfg/'predictions.csv').open(newline='',encoding='utf-8') as f:cached={r['file']:r for r in csv.DictReader(f)}
    hog=alpr.load_detector();engine=make_ocr();rows=[]
    manifest=prepare_data.load_manifest()
    for i,stem in enumerate(manifest['validation'],1):
        image=alpr.image_for(stem);gt,actual=alpr.annotation(stem); row={'file':stem+'.jpg','actual':actual}
        # Alternate evaluation order to reduce systematic warm/cache effects.
        runs=[('v2',lambda:predict_v2(image,hog,engine,bundle['v2'])),('v3',lambda:predict_v3(image,hog,engine,bundle))]
        if i%2==0:runs.reverse()
        for p,fn in runs:
            start=time.perf_counter();c=fn();elapsed=time.perf_counter()-start
            text=c['text'];box=c['box'];iou=alpr.overlap_iou(gt,box) if box is not None else 0.
            row.update({p+'_predicted':text,p+'_box':box,p+'_iou':iou,p+'_localized':int(iou>=.5),p+'_exact':int(iou>=.5 and text==actual),p+'_similarity':similarity(text,actual),p+'_seconds':elapsed})
        old=cached[row['file']]; oldbox=json.loads(old['predicted_box']) if old['predicted_box'] else None
        row['matches_cached_selected']=int(row['v3_predicted']==old['predicted'] and (list(row['v3_box']) if row['v3_box'] else None)==oldbox)
        rows.append(row)
        if i%10==0:print(f'Replayed {i}/{len(manifest["validation"])} validation images.',flush=True)
    result={'selected_config':cfg,'v2':summarize(rows,'v2'),'v3':summarize(rows,'v3'),
            'selected_matches_cached':sum(r['matches_cached_selected'] for r in rows),'images':len(rows),
            'note':'Fresh development validation replay only, not a held-out evaluation. CPU times exclude image loading and recognizer initialization.'}
    write_csv(out/'validation_replay_predictions.csv',rows);write_json(out/'validation_replay.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
