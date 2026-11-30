"""Inference for the validation-selected still-image box-refinement experiment."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import cv2
import joblib

import alpr
from optimize_boxes import feature_batch, predict_geometry, generate_options, choose_option
from predict_ranked import predict as predict_v2
from run_experiments import make_ocr, find_candidates, recognize

ROOT=Path(__file__).resolve().parent
PIPELINE_PATH=ROOT/'models/box_refinement/pipeline.joblib'


def required_variants(bundle):
    name=bundle['selected_config']
    if name=='v2_original': return ()
    if name=='v2_soft': return ('soft',)
    if name=='v2_full': return ('full',)
    if name=='v2_max_across_crops':return ('soft','full')
    mode=bundle['union_rankers'][name]['mode']
    return ('soft','full') if mode=='union_both' else (mode.removeprefix('union_'),)


def predict(image,hog,engine,bundle):
    selected_config=bundle['selected_config']; variants=required_variants(bundle)
    if selected_config=='v2_original':
        answer=predict_v2(image,hog,engine,bundle['v2'])
        return {**answer,'variant':'original','configuration':selected_config}
    candidates=[]
    for box,margin in find_candidates(image,hog,.30):
        text,confidence=recognize(image,box,engine,'raw_p04')
        candidates.append({'box':box,'text':text,'ocr_score':confidence,'detector_score':margin})
    if not candidates:
        return {'box':None,'text':'','ocr_score':None,'detector_score':None,'variant':None,'ranking_score':None,'configuration':selected_config}
    compact,hog_features=feature_batch(image,[c['box'] for c in candidates])
    deltas=predict_geometry(bundle['refiner'],compact,hog_features)
    options=generate_options(image,candidates,deltas,engine,variants=variants)
    chosen,score=choose_option(options,(image.shape[1],image.shape[0]),selected_config,bundle['v2'],bundle['union_rankers'])
    return {**chosen,'ranking_score':score,'configuration':selected_config}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('image',type=Path)
    ap.add_argument('--output',type=Path,default=ROOT/'results/box_refinement/preview.jpg')
    ap.add_argument('--pipeline',type=Path,default=PIPELINE_PATH)
    args=ap.parse_args();image=cv2.imread(str(args.image))
    if image is None:ap.error(f'Could not load {args.image}')
    result=predict(image,alpr.load_detector(),make_ocr(),joblib.load(args.pipeline))
    alpr.annotate_image(image,result,args.output)
    print(json.dumps(result,indent=2));print(f'Annotated image: {args.output}')


if __name__=='__main__':main()
