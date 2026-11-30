"""Run the saved detector and OCR with the validation-selected candidate ranker.

The ranker was trained using the 80 additional training images only. It uses
candidate features available at inference, with no annotated box or plate text.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import cv2
import joblib
import numpy as np
import alpr
from optimize_ranking import features, manual_score, ranker_scores, FEATURES
from run_experiments import make_ocr, find_candidates, recognize

ROOT=Path(__file__).resolve().parent
RANKER_PATH=ROOT/'models/optimization_v2/rankers.joblib'


def predict(image,hog,engine,ranker):
    items=[]
    for box,margin in find_candidates(image,hog,.30):
        text,confidence=recognize(image,box,engine,'raw_p04')
        items.append({'box':box,'text':text,'detector_score':margin,'ocr_score':confidence})
    if not items:return {'box':None,'text':'','detector_score':None,'ocr_score':None,'ranking_score':None,'ranker':ranker['selected']}
    name=ranker['selected']
    if name=='original_manual':scores=np.asarray([manual_score(c) for c in items])
    else:
        if ranker['feature_names']!=FEATURES:raise ValueError('Saved ranker feature ordering differs from the source code.')
        X=features({'candidates':items},(image.shape[1],image.shape[0]))
        scores=ranker_scores(name,ranker['models'][name],ranker['scaler'],X)
    idx=int(np.argmax(scores));return {**items[idx],'ranking_score':float(scores[idx]),'ranker':name}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('image',type=Path);ap.add_argument('--output',type=Path,default=ROOT/'results/optimization_v2/preview.jpg');ap.add_argument('--ranker-path',type=Path,default=RANKER_PATH); args=ap.parse_args()
    image=cv2.imread(str(args.image))
    if image is None:ap.error(f'Could not load {args.image}')
    result=predict(image,alpr.load_detector(),make_ocr(),joblib.load(args.ranker_path))
    alpr.annotate_image(image,result,args.output)
    print(json.dumps(result,indent=2));print(f'Annotated image saved to {args.output}')


if __name__=='__main__':main()
