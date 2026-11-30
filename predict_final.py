"""Run the selected V3 ranking model from the professor-feedback experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import joblib

import alpr
from compare_rankers import BASE_PIPELINE, DEFAULT_MODEL, FEATURE_NAMES, sha256
from predict_refined import predict as predict_refined
from run_experiments import make_ocr

ROOT = Path(__file__).resolve().parent


def load_final_pipeline(ranker_path=DEFAULT_MODEL, base_path=BASE_PIPELINE):
    # These files are the trusted artifacts fitted by this project. Do not load
    # arbitrary joblib files received from an unknown source.
    selected = joblib.load(ranker_path)
    if selected['feature_names'] != FEATURE_NAMES:
        raise ValueError('Ranker feature order differs from the V3 feature implementation.')
    if selected['base_pipeline_sha256'] != sha256(base_path):
        raise ValueError('Expected the original V3 box-refinement model from this experiment.')
    if selected['detector_sha256'] != sha256(alpr.MODEL_PATH):
        raise ValueError('Expected the original saved HOG/SVM detector.')
    base = joblib.load(base_path)
    return {**base, 'selected_config': 'union_both_final',
            'union_rankers': {**base['union_rankers'], 'union_both_final': selected['ranking_model']},
            'final_configuration': selected['configuration'], 'final_family': selected['family']}


def predict(image, hog, engine, bundle):
    result = predict_refined(image, hog, engine, bundle)
    return {**result, 'configuration': bundle['final_configuration'], 'ranking_model': bundle['final_family']}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('image', type=Path)
    ap.add_argument('--output', type=Path, default=ROOT/'results/final_preview.jpg')
    ap.add_argument('--ranker', type=Path, default=DEFAULT_MODEL)
    ap.add_argument('--base-pipeline', type=Path, default=BASE_PIPELINE)
    args = ap.parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        ap.error(f'Could not load {args.image}')
    result = predict(image, alpr.load_detector(), make_ocr(), load_final_pipeline(args.ranker, args.base_pipeline))
    alpr.annotate_image(image, result, args.output)
    print(json.dumps(result, indent=2))
    print(f'Annotated image: {args.output}')


if __name__ == '__main__':
    main()
