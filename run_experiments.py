"""Reproducible, staged OpenALPR still-image benchmark for ECEGR 4750.

Validation selects the model and OCR configuration. The new test set is evaluated
only after that configuration has been saved. The original proposal files and
weights are preserved in their original locations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import time
import warnings
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import onnxruntime as ort
from rapidocr import RapidOCR
from sklearn.svm import LinearSVC

import alpr
import prepare_data

ROOT = Path(__file__).resolve().parent
BASELINE_PATH = ROOT / 'models/plate_hog_svm.npz'
MANIFEST_PATH = ROOT / 'manifest_expanded.json'
PREPROCESS = {
    'raw_p04': (0.04, 'raw'),  # original configuration
    'raw_p12': (0.12, 'raw'),  # more context around each proposed region
    'clahe_p04': (0.04, 'clahe'),
    'otsu_p04': (0.04, 'otsu'),
}
RANKINGS = ('original', 'detector_only', 'ocr_heavy')
ORIGINAL_CONFIG = {'model': 'saved40_C0.1', 'train_images': 40, 'C': 0.1,
                   'prep': 'raw_p04', 'threshold': 0.30, 'ranking': 'original'}
THREADS = 2
OCR_MODEL_PATH = Path(importlib.metadata.distribution('rapidocr').locate_file('rapidocr/models/PP-OCRv6_rec_small.onnx'))


def timestamp():
    return datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(timespec='seconds')


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',encoding='utf-8',newline='') as output:
        writer = csv.DictWriter(output,fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key:json.dumps(value) if isinstance(value,(list,tuple,dict)) else value
                             for key,value in row.items()})


def manifest_hash():
    return hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()


def commit_id():
    try:
        return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        return 'source archive (no .git directory)'


def get_environment():
    versions={name:importlib.metadata.version(name) for name in (
        'numpy','opencv-python-headless','scikit-learn','rapidocr','onnxruntime','matplotlib')}
    model = OCR_MODEL_PATH
    return {'timestamp':timestamp(),'python':platform.python_version(),'platform':platform.platform(),
            'cpu_only':True,'onnxruntime_telemetry_disabled':True,'inference_network_policy':os.environ.get('ALPR_NETWORK_DISABLED','telemetry disabled; local model required'),'opencv_threads':THREADS,'onnxruntime_intra_threads':THREADS,
            'onnxruntime_inter_threads':1,'versions':versions,'recognizer':'RapidOCR PP-OCRv6 small',
            'recognizer_sha256':hashlib.sha256(model.read_bytes()).hexdigest() if model.is_file() else None,
            'dataset_manifest_sha256':manifest_hash(),'git_commit_at_start':commit_id()}


def make_ocr():
    cv2.setNumThreads(THREADS)
    ort.disable_telemetry_events()
    if not OCR_MODEL_PATH.is_file():
        raise FileNotFoundError('The packaged PP-OCRv6 small ONNX model is missing; install the pinned RapidOCR wheel first.')
    engine=RapidOCR(params={'EngineConfig.onnxruntime.intra_op_num_threads':THREADS,
                            'EngineConfig.onnxruntime.inter_op_num_threads':1,
                            'Global.log_level':'error','Global.use_det':False,
                            'Global.use_cls':False,'Rec.model_path':str(OCR_MODEL_PATH)})
    # Initialize the lazy recognizer before timing any benchmark images.
    warmup=np.full((100,240,3),255,np.uint8)
    cv2.putText(warmup,'ABC123',(10,68),cv2.FONT_HERSHEY_SIMPLEX,1.4,(0,0,0),3)
    engine(warmup,use_det=False,use_cls=False)
    return engine


def extract_training_patches(stems):
    """Match the original positive/negative sampling protocol with checks."""
    rng=random.Random(43)
    hog=alpr.make_hog()
    inputs,labels=[],[]
    negative_shortfalls=[]
    boundaries=[]
    for stem in stems:
        img=alpr.image_for(stem)
        box,_=alpr.annotation(stem)
        x,y,w,h=box
        height,width=img.shape[:2]
        for margin in (0.0,0.08,0.16):
            dx,dy=round(w*margin),round(h*margin)
            patch=img[max(0,y-dy):min(height,y+h+dy),max(0,x-dx):min(width,x+w+dx)]
            inputs.append(alpr.features(hog,patch)); labels.append(1)
        for _ in range(12):
            negative=None
            for _attempt in range(100):
                nw=max(1,min(round(w*rng.uniform(0.6,2.4)),width-1))
                nh=max(1,min(round(nw/2),height-1))
                nx=rng.randrange(width-nw); ny=rng.randrange(height-nh)
                if alpr.overlap_iou(box,(nx,ny,nw,nh)) < 0.01:
                    negative=img[ny:ny+nh,nx:nx+nw]
                    break
            if negative is None:
                negative_shortfalls.append(stem)
                continue
            inputs.append(alpr.features(hog,negative)); labels.append(0)
        boundaries.append(len(labels))
    return np.asarray(inputs,dtype=np.float32),np.asarray(labels),boundaries,negative_shortfalls


def find_candidates(image,hog,threshold):
    if threshold==0.30:
        return alpr.candidates(image,hog,limit=8)
    boxes,scores=hog.detectMultiScale(image,hitThreshold=threshold,winStride=(8,8),
                                     padding=(0,0),scale=1.06,groupThreshold=0)
    ranked=sorted(((tuple(map(int,b)),float(s)) for b,s in zip(boxes,scores)),
                  key=lambda p:p[1],reverse=True)
    kept=[]
    for box,score in ranked:
        if all(alpr.overlap_iou(box,old)<0.45 for old,_ in kept):
            kept.append((box,score))
            if len(kept)==8:
                break
    return kept


def recognize(image,box,engine,prep):
    if prep=='raw_p04':
        return alpr.read_plate(image,tuple(box),engine)
    fraction,transform=PREPROCESS[prep]
    x,y,w,h=box
    dx,dy=max(2,round(w*fraction)),max(1,round(h*fraction))
    crop=image[max(0,y-dy):min(image.shape[0],y+h+dy),max(0,x-dx):min(image.shape[1],x+w+dx)]
    if crop.size==0:
        return '',0.0
    scale=max(1.0,110/crop.shape[0])
    crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    if transform!='raw':
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        if transform=='clahe':
            gray=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(gray)
        else:
            _,gray=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        crop=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    output=engine(crop,use_det=False,use_cls=False)
    texts=getattr(output,'txts',()) or ()
    scores=getattr(output,'scores',()) or ()
    return (alpr.clean_text(texts[0]),float(scores[0])) if texts else ('',0.0)


def choose_candidate(candidates,ranking):
    def score(c):
        if ranking=='detector_only':
            return c['detector_score']
        weight=0.7 if ranking=='original' else 1.4
        penalty=0.25 if 5<=len(c['text'])<=8 else -0.75
        return c['detector_score']+weight*c['ocr_score']+penalty
    return max(candidates,key=score) if candidates else None


def similarity(predicted,actual):
    return 1-alpr.edit_distance(predicted,actual)/max(len(predicted),len(actual),1)


def candidate_metrics(records,ranking):
    rows=[]
    for rec in records:
        tic=time.perf_counter()
        chosen=choose_candidate(rec['candidates'],ranking)
        elapsed=rec['seconds']+(time.perf_counter()-tic)
        gt=rec['actual_box']; actual=rec['actual']
        iou=alpr.overlap_iou(gt,chosen['box']) if chosen else 0.0
        text=chosen['text'] if chosen else ''
        best_iou=max((alpr.overlap_iou(gt,c['box']) for c in rec['candidates']),default=0.0)
        rows.append({'file':rec['stem']+'.jpg','actual':actual,'predicted':text,
                     'actual_box':gt,'predicted_box':chosen['box'] if chosen else None,
                     'iou':round(iou,6),'detected_iou_0_5':int(iou>=0.5),
                     'exact_match':int(iou>=0.5 and text==actual),
                     'normalized_char_similarity':round(similarity(text,actual),6),
                     'top8_iou':round(best_iou,6),'top8_coverage':int(best_iou>=0.5),
                     'candidates':len(rec['candidates']), 'seconds':round(elapsed,6),
                     'detector_score':chosen['detector_score'] if chosen else None,
                     'ocr_score':chosen['ocr_score'] if chosen else None})
    n=len(rows); loc=sum(r['detected_iou_0_5'] for r in rows); exact=sum(r['exact_match'] for r in rows)
    covered=sum(r['top8_coverage'] for r in rows)
    return rows,{'images':n,'localized':loc,'exact_match':exact,'localization_recall':loc/n,
                 'end_to_end_accuracy':exact/n,'ocr_exact_given_localized':exact/loc if loc else None,
                 'mean_char_similarity':float(np.mean([r['normalized_char_similarity'] for r in rows])),
                 'mean_seconds':float(np.mean([r['seconds'] for r in rows])),
                 'median_seconds':float(np.median([r['seconds'] for r in rows])),
                 'top8_covered':covered,'top8_coverage':covered/n}


class Study:
    def __init__(self,output_dir,model_dir):
        self.out=output_dir.resolve(); self.model_dir=model_dir.resolve()
        self.out.mkdir(parents=True,exist_ok=True); self.model_dir.mkdir(parents=True,exist_ok=True)
        self.manifest=prepare_data.load_manifest()
        self.engine=make_ocr()
        self.metrics_path=self.out/'summary.json'
        self.metrics=json.loads(self.metrics_path.read_text()) if self.metrics_path.exists() else []
        previous=self.out/'environment.json'
        env=get_environment()
        if previous.exists():
            saved=json.loads(previous.read_text())
            if saved['dataset_manifest_sha256']!=env['dataset_manifest_sha256'] or saved['versions']!=env['versions']:
                raise RuntimeError('Environment or dataset changed; use a new output directory.')
        else:
            write_json(previous,env)

    def note(self,text):
        line=f'[{timestamp()}] {text}'
        print(line,flush=True)
        with (self.out/'progress_log.md').open('a',encoding='utf-8') as log:
            log.write('- '+line+'\n')

    def save_summary(self,metric):
        self.metrics=[m for m in self.metrics if m['run_id']!=metric['run_id']]+[metric]
        write_json(self.metrics_path,self.metrics)
        write_csv(self.out/'summary.csv',self.metrics)

    def model_path(self,name):
        return BASELINE_PATH if name==ORIGINAL_CONFIG['model'] else self.model_dir/(name+'.npz')

    def train(self):
        self.note('Extracting positive and negative HOG patches from 120 training images; subsets are nested.')
        X,y,boundaries,shortfalls=extract_training_patches(self.manifest['train'])
        if shortfalls:
            self.note(f'{len(shortfalls)} requested background patches could not be sampled without overlap and were omitted.')
        specs=[(40,0.1),(80,0.1),(120,0.1),(120,0.01),(120,1.0)]
        training=[]
        for n,C in specs:
            name=f'train{n}_C{C:g}'
            end=boundaries[n-1]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                start=time.perf_counter()
                clf=LinearSVC(C=C,class_weight='balanced',random_state=42,max_iter=5000)
                clf.fit(X[:end],y[:end])
                elapsed=time.perf_counter()-start
            report={'model':name,'training_images':n,'C':C,'positive_patches':int(y[:end].sum()),
                    'negative_patches':int((y[:end]==0).sum()),'fit_seconds':elapsed,
                    'iterations':int(clf.n_iter_),'warnings':[str(w.message) for w in caught]}
            np.savez(self.model_path(name),weights=clf.coef_.ravel().astype(np.float32),
                     bias=np.float32(clf.intercept_[0]),training_images=np.int32(n))
            if n==40:
                with np.load(BASELINE_PATH) as saved:
                    report['max_abs_weight_difference_from_saved']=float(np.max(np.abs(saved['weights']-clf.coef_.ravel())))
                    report['abs_bias_difference_from_saved']=abs(float(saved['bias'])-float(clf.intercept_[0]))
            training.append(report)
            self.note(f"Trained {name}: {report['positive_patches']} positive / {report['negative_patches']} negative, {report['fit_seconds']:.2f} s, {len(caught)} warnings.")
            for item in caught:
                self.note(f'Training warning ({name}): {item.message}')
        write_json(self.out/'training.json',training)
        write_csv(self.out/'training.csv',training)
        return training

    def candidates(self,split,config,allow_cache=True):
        model=config['model']; prep=config['prep']; threshold=config['threshold']
        key=f'{split}__{model}__{prep}__h{threshold:g}'
        path=self.out/'candidate_cache'/(key+'.json')
        if allow_cache and path.exists():
            stored=json.loads(path.read_text(encoding='utf-8'))
            if stored['manifest_sha256']==manifest_hash() and stored['model_sha256']==hashlib.sha256(self.model_path(model).read_bytes()).hexdigest():
                self.note(f'Reusing measured proposals and recognizer outputs for {key}.')
                return stored['records']
        ids=self.manifest[split]
        hog=alpr.load_detector(self.model_path(model))
        records=[]
        self.note(f'Evaluating {key} ({len(ids)} images).')
        for i,stem in enumerate(ids,1):
            image=alpr.image_for(stem); actual_box,actual=alpr.annotation(stem)
            start=time.perf_counter()
            items=[]
            for box,det_score in find_candidates(image,hog,threshold):
                text,ocr_score=recognize(image,box,self.engine,prep)
                items.append({'box':box,'detector_score':det_score,'ocr_score':ocr_score,'text':text})
            records.append({'stem':stem,'actual_box':actual_box,'actual':actual,
                            'seconds':time.perf_counter()-start,'candidates':items})
            if i%10==0 or i==len(ids):
                print(f'  {key}: {i}/{len(ids)} images',flush=True)
        write_json(path,{'manifest_sha256':manifest_hash(),'model_sha256':hashlib.sha256(self.model_path(model).read_bytes()).hexdigest(),'records':records})
        return records

    def pipeline(self,run_id,stage,split,config,records=None):
        if records is None:
            records=self.candidates(split,config,allow_cache=(split!='test'))
        rows,metric=candidate_metrics(records,config['ranking'])
        metric={'run_id':run_id,'stage':stage,'split':split,'task':'pipeline',**config,**metric}
        metric['timing_note']='CPU detector + OCR for up to 8 proposals, plus ranking; cached ranking variants share the measured detector/OCR time.'
        self.store_run(run_id,rows,metric)
        self.note(f"{run_id}: localization {metric['localized']}/{metric['images']}; exact {metric['exact_match']}/{metric['images']}; top-8 coverage {metric['top8_covered']}/{metric['images']}; mean similarity {metric['mean_char_similarity']:.3f}; {metric['mean_seconds']:.3f}s/image.")
        return metric

    def oracle(self,run_id,split,prep):
        self.note(f'Evaluating OCR on annotated (ground-truth) boxes: {split}, {prep}.')
        rows=[]
        for stem in self.manifest[split]:
            image=alpr.image_for(stem); gt,actual=alpr.annotation(stem)
            start=time.perf_counter(); predicted,confidence=recognize(image,gt,self.engine,prep)
            elapsed=time.perf_counter()-start
            rows.append({'file':stem+'.jpg','actual_box':gt,'actual':actual,'predicted':predicted,
                         'ocr_only_exact':int(predicted==actual),'normalized_char_similarity':round(similarity(predicted,actual),6),
                         'seconds':round(elapsed,6),'ocr_score':confidence})
        n=len(rows); exact=sum(r['ocr_only_exact'] for r in rows)
        metric={'run_id':run_id,'stage':'oracle_ocr','split':split,'task':'ground_truth_crop_ocr',
                'prep':prep,'images':n,'ocr_only_exact':exact,'ocr_only_accuracy':exact/n,
                'mean_char_similarity':float(np.mean([r['normalized_char_similarity'] for r in rows])),
                'mean_seconds':float(np.mean([r['seconds'] for r in rows])),
                'median_seconds':float(np.median([r['seconds'] for r in rows]))}
        self.store_run(run_id,rows,metric)
        self.note(f"{run_id}: OCR exact {exact}/{n}; mean similarity {metric['mean_char_similarity']:.3f}.")
        return metric

    def store_run(self,run_id,rows,metric):
        folder=self.out/'runs'/run_id
        write_csv(folder/'predictions.csv',rows)
        write_json(folder/'metrics.json',metric)
        self.save_summary(metric)

    @staticmethod
    def score(m):
        # Primary criterion is exact end-to-end recognition on validation only.
        # Secondary criteria are selected-box localization and character similarity.
        # Stable ordering of the input list breaks any remaining ties.
        return (m['exact_match'],m['localized'],m['mean_char_similarity'])

    @staticmethod
    def config(metric):
        return {key:metric[key] for key in ORIGINAL_CONFIG}

    def validate(self):
        if (self.out/'selected_config.json').exists():
            raise RuntimeError('Validation has already been locked. Use a new output directory to change the study.')
        self.note('Start validation. The new held-out test images will not be used to choose settings.')
        self.train()
        self.pipeline('E00_historical_test_recheck','historical_recheck','historical_test',ORIGINAL_CONFIG)
        # Same OCR and ranking settings for all model size / regularization comparisons.
        grid=[]
        for i,(name,n,C) in enumerate([('saved40_C0.1',40,0.1),('train40_C0.1',40,0.1),
                ('train80_C0.1',80,0.1),('train120_C0.1',120,0.1),('train120_C0.01',120,0.01),('train120_C1',120,1.0)],1):
            config={**ORIGINAL_CONFIG,'model':name,'train_images':n,'C':C}
            grid.append(self.pipeline(f'E01_{i}_{name}','detector_grid','validation',config))
        best=max(grid,key=self.score)
        chosen_detector=self.config(best)
        self.note(f"Selected detector for OCR/ranking experiments: {best['model']} (validation run {best['run_id']}).")
        for prep in PREPROCESS:
            self.oracle('E02_val_'+prep,'validation',prep)
        # Compare OCR preprocessing and ranking on the chosen detector, including
        # unsuccessful attempts. All combinations use the same 30 validation images.
        comparison=[]
        for prep in PREPROCESS:
            config={**chosen_detector,'prep':prep}
            records=self.candidates('validation',config)
            for ranking in RANKINGS:
                modified={**config,'ranking':ranking}
                comparison.append(self.pipeline(f'E03_{prep}_{ranking}','ocr_ranking_grid','validation',modified,records))
        best_prep=max(comparison,key=self.score)
        # Lowering the score threshold may recover proposals but can admit clutter.
        relaxed={**self.config(best_prep),'threshold':0.0}
        lower=self.pipeline('E04_relaxed_threshold','threshold','validation',relaxed)
        candidates=grid+comparison+[lower]
        final=max(candidates,key=self.score)
        config=self.config(final)
        selected={'locked_at':timestamp(),'selection_rule':'Maximize validation exact-match count; then localization count; then mean normalized character similarity; remaining ties keep earliest run.',
                  'validation_run':final['run_id'],'config':config,'validation_metrics':final,
                  'compared_runs':[m['run_id'] for m in candidates], 'manifest_sha256':manifest_hash(),
                  'model_sha256':hashlib.sha256(self.model_path(config['model']).read_bytes()).hexdigest(),
                  'git_commit':commit_id()}
        write_json(self.out/'selected_config.json',selected)
        self.note(f"Validation configuration LOCKED: {json.dumps(config)}; chosen from {final['run_id']}. No new-test prediction has been made.")

    def test(self):
        path=self.out/'selected_config.json'
        if not path.exists():
            raise RuntimeError('Run validation first and lock the configuration before evaluating the new test set.')
        selected=json.loads(path.read_text(encoding='utf-8')); config=selected['config']
        if selected['manifest_sha256']!=manifest_hash() or selected['model_sha256']!=hashlib.sha256(self.model_path(config['model']).read_bytes()).hexdigest():
            raise RuntimeError('Dataset or selected model differs from the locked validation configuration.')
        if (self.out/'final_test_comparison.json').exists():
            raise RuntimeError('Final test was already completed; use a separate output directory for reproduction.')
        self.note('Begin held-out test of the saved baseline and locked configuration on the same 40 new images.')
        base=self.pipeline('E05_test_baseline','final_comparison','test',ORIGINAL_CONFIG)
        final=self.pipeline('E05_test_selected','final_comparison','test',config)
        oracle_base=self.oracle('E06_test_oracle_raw','test','raw_p04')
        oracle_selected=oracle_base if config['prep']=='raw_p04' else self.oracle('E06_test_oracle_selected','test',config['prep'])
        with (self.out/'runs/E05_test_baseline/predictions.csv').open(newline='',encoding='utf-8') as f:
            old={r['file']:r for r in csv.DictReader(f)}
        with (self.out/'runs/E05_test_selected/predictions.csv').open(newline='',encoding='utf-8') as f:
            new={r['file']:r for r in csv.DictReader(f)}
        assert old.keys()==new.keys()
        transitions={name:[] for name in ('both_exact','improved','regressed','neither_exact')}
        for key,a in old.items():
            b=new[key]
            outcome={(1,1):'both_exact',(0,1):'improved',(1,0):'regressed',(0,0):'neither_exact'}[(int(a['exact_match']),int(b['exact_match']))]
            transitions[outcome].append(key)
        categories={'localized_wrong_text':[],'proposal_present_but_wrong_selection':[], 'no_matched_proposal':[]}
        for key,row in new.items():
            if int(row['exact_match']):
                continue
            if int(row['detected_iou_0_5']):
                categories['localized_wrong_text'].append(key)
            elif int(row['top8_coverage']):
                categories['proposal_present_but_wrong_selection'].append(key)
            else:
                categories['no_matched_proposal'].append(key)
        result={'baseline':base,'selected':final,'oracle_raw':oracle_base,'oracle_selected':oracle_selected,
                'paired_exact_match_transitions':{k:{'count':len(v),'files':v} for k,v in transitions.items()},
                'selected_error_categories':{k:{'count':len(v),'files':v} for k,v in categories.items()},
                'changes':{'localization_percentage_points':100*(final['localization_recall']-base['localization_recall']),
                           'end_to_end_percentage_points':100*(final['end_to_end_accuracy']-base['end_to_end_accuracy']),
                           'normalized_char_similarity_points':100*(final['mean_char_similarity']-base['mean_char_similarity'])}}
        write_json(self.out/'final_test_comparison.json',result)
        self.note(f"Test complete. New exact-match successes: {len(transitions['improved'])}; regressions: {len(transitions['regressed'])}. Errors: { {k:len(v) for k,v in categories.items()} }. Settings remain locked.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('validation','test','all'),default='all')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'results'/'reproduced')
    parser.add_argument('--model-dir',type=Path,default=ROOT/'models'/'reproduced')
    args=parser.parse_args()
    # Check all input files before starting. No image belongs to multiple split lists.
    manifest=prepare_data.load_manifest()
    missing=[stem for key in prepare_data.SPLIT_KEYS[:-1] for stem in manifest[key]
             if not (alpr.DATA_DIR/(stem+'.jpg')).is_file() or not (alpr.DATA_DIR/(stem+'.txt')).is_file()]
    if missing:
        parser.error(f'{len(missing)} images are missing; run python prepare_data.py first.')
    study=Study(args.output_dir,args.model_dir)
    try:
        if args.stage in ('validation','all'):
            study.validate()
        if args.stage in ('test','all'):
            study.test()
    except Exception as exc:
        study.note(f'Run stopped: {type(exc).__name__}: {exc}')
        raise


if __name__=='__main__':
    main()
