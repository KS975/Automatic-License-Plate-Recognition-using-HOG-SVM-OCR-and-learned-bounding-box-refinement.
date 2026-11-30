"""Learn plate box corrections and compare OCR on original/refined candidates.

The 80 extra training images are the only labels used to fit the box refiners
and new rankers. Each training refinement used by a ranker is out of fold by
image. The 30-item development validation partition chooses the pipeline.
Neither the previous 40-image test nor the fresh reserve is inspected here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

import alpr
import prepare_data
from optimize_ranking import features as v2_features, ranker_scores, manual_score, load_cached
from run_experiments import make_ocr, recognize, find_candidates, similarity, timestamp, write_json, write_csv, get_environment

ROOT = Path(__file__).resolve().parent
V2_DIR = ROOT / 'results/optimization_v2'
V2_MODEL = ROOT / 'models/optimization_v2/rankers.joblib'
TRAIN_CACHE = V2_DIR / 'ranker_training_candidates.json'
BOX_STRENGTHS = {'soft': .60, 'full': 1.0}
GEOMETRY_MODELS = ('median', 'ridge_compact', 'ridge_hog', 'extra_trees')
JITTER_PER_IMAGE = 36
HOG = alpr.make_hog()


def log(out, message):
    line = f'[{timestamp()}] {message}'
    print(line, flush=True)
    with (out / 'progress_log.md').open('a', encoding='utf-8') as f:
        f.write('- ' + line + '\n')


def clip_box(box, dims):
    """Round xywh to a nonempty image-contained box."""
    W, H = dims
    x, y, w, h = map(float, box)
    x1 = min(max(round(x), 0), W - 1); y1 = min(max(round(y), 0), H - 1)
    x2 = min(max(round(x + w), x1 + 1), W); y2 = min(max(round(y + h), y1 + 1), H)
    return (x1, y1, x2 - x1, y2 - y1)


def correction_target(box, gt):
    x, y, w, h = box; gx, gy, gw, gh = gt
    return np.asarray([(gx + gw/2 - x - w/2)/w, (gy+gh/2-y-h/2)/h,
                       np.log(gw/w), np.log(gh/h)], dtype=np.float32)


def apply_correction(box, delta, dims, strength):
    x, y, w, h = box
    dx, dy, dw, dh = np.clip(np.asarray(delta, dtype=float), [-.48,-.38,-.62,-.62], [.48,.38,.62,.62]) * strength
    cx = x + w/2 + dx*w; cy = y + h/2 + dy*h
    nw = max(4., w*np.exp(dw)); nh = max(2., h*np.exp(dh))
    return clip_box((cx-nw/2, cy-nh/2, nw, nh), dims)


def context_features(image, box):
    """Fixed context around the proposed box, with no ground truth at inference."""
    W, H = image.shape[1], image.shape[0]
    x, y, w, h = box
    pad_x = max(2, round(.4*w)); pad_y = max(2, round(.4*h))
    left, top, right, bottom = x-pad_x, y-pad_y, x+w+pad_x, y+h+pad_y
    patch = image[max(0,top):min(H,bottom), max(0,left):min(W,right)]
    patch = cv2.copyMakeBorder(patch, max(0,-top), max(0,bottom-H), max(0,-left), max(0,right-W), cv2.BORDER_REPLICATE)
    gray8 = cv2.cvtColor(cv2.resize(patch, (80,40), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gray = gray8.astype(np.float32)/255.
    zx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    zy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    # Low-resolution appearance and directional edge maps capture the spatial
    # location of the plate/characters within the local search window.
    norm = (gray-gray.mean())/max(float(gray.std()), .06)
    fields = [np.array([np.log(w/W), np.log(h/H), np.log(w/h), (x+w/2)/W, (y+h/2)/H,
                        gray.mean(),gray.std()],dtype=np.float32),
              cv2.resize(norm, (20,10), interpolation=cv2.INTER_AREA).ravel(),
              cv2.resize(zx, (16,8), interpolation=cv2.INTER_AREA).ravel(),
              cv2.resize(zy, (16,8), interpolation=cv2.INTER_AREA).ravel(),
              zx.mean(axis=0).reshape(20,4).mean(axis=1), zy.mean(axis=1).reshape(10,4).mean(axis=1),
              gray.mean(axis=0).reshape(20,4).mean(axis=1), gray.mean(axis=1).reshape(10,4).mean(axis=1)]
    compact = np.concatenate(fields).astype(np.float32)
    hist = HOG.compute(cv2.resize(gray8, alpr.HOG_WINDOW, interpolation=cv2.INTER_AREA)).ravel().astype(np.float32)
    return compact, np.concatenate([compact, hist]).astype(np.float32)


def feature_batch(image, boxes):
    if not boxes:
        return None, None
    features = [context_features(image, b) for b in boxes]
    return np.stack([a for a,_ in features]), np.stack([b for _,b in features])


def jitter_boxes(gt, dims, seed):
    rng = np.random.default_rng(seed)
    x,y,w,h = gt; cx=x+w/2; cy=y+h/2
    result=[]; seen=set()
    for _ in range(JITTER_PER_IMAGE*30):
        if len(result)==JITTER_PER_IMAGE: break
        # Original HOG windows have approximately a 2:1 aspect ratio. Sample
        # detector-like scale and translation errors around annotated training boxes.
        width=w*np.exp(rng.uniform(-.5,.5)); height=width/2
        ccx=cx+rng.uniform(-.34,.34)*width; ccy=cy+rng.uniform(-.23,.16)*height
        b=clip_box((ccx-width/2,ccy-height/2,width,height),dims)
        if b in seen or alpr.overlap_iou(gt,b)<.25:continue
        seen.add(b);result.append(b)
    return result


def build_groups(records, out):
    groups=[]; real_count=synth_count=0
    for i,r in enumerate(records):
        image=alpr.image_for(r['stem']); dims=(image.shape[1],image.shape[0]); gt=r['actual_box']
        boxes=[c['box'] for c in r['candidates']]
        compact,hog=feature_batch(image,boxes)
        near=[j for j,b in enumerate(boxes) if alpr.overlap_iou(gt,b)>=.25]
        synth=jitter_boxes(gt,dims,20261129+i)
        cs,hs=feature_batch(image,synth)
        if cs is None:raise ValueError(f'No valid jitter samples for {r["stem"]}')
        real_targets=np.asarray([correction_target(boxes[j],gt) for j in near],dtype=np.float32).reshape(-1,4)
        sy=np.asarray([correction_target(b,gt) for b in synth],dtype=np.float32)
        train_c=np.concatenate([compact[near] if near else np.empty((0,cs.shape[1]),dtype=np.float32),cs])
        train_h=np.concatenate([hog[near] if near else np.empty((0,hs.shape[1]),dtype=np.float32),hs])
        targets=np.concatenate([real_targets,sy])
        weights=np.r_[np.full(len(near),6.),np.ones(len(synth))]
        weights=weights/weights.sum()*len(weights)
        groups.append({'stem':r['stem'],'dims':dims,'boxes':boxes,'candidate_compact':compact,'candidate_hog':hog,
                       'compact':train_c,'hog':train_h,'targets':targets,'weights':weights,'real_targets':real_targets})
        real_count+=len(near);synth_count+=len(synth)
        if (i+1)%20==0:log(out,f'Collected regression samples for {i+1}/{len(records)} training images.')
    write_json(out/'regression_training.json',{'train_images':len(groups),'real_near_proposals':real_count,'synthetic_jitter_proposals':synth_count,
                'real_iou_threshold':.25,'jitter_per_image_max':JITTER_PER_IMAGE,'compact_features':int(groups[0]['compact'].shape[1]),
                'hog_plus_compact_features':int(groups[0]['hog'].shape[1]),'real_sample_weight':6,'folds':5,'seed':20261129})
    return groups


def fit_geometry(name, groups):
    if name=='median':
        y=np.concatenate([g['real_targets'] for g in groups])
        return {'name':name,'delta':np.median(y,axis=0)}
    key='hog' if name=='ridge_hog' else 'compact'
    X=np.concatenate([g[key] for g in groups]);Y=np.concatenate([g['targets'] for g in groups]); weights=np.concatenate([g['weights'] for g in groups])
    if name.startswith('ridge'):
        scaler=StandardScaler().fit(X,sample_weight=weights)
        alpha=110. if name=='ridge_hog' else 35.
        estimator=Ridge(alpha=alpha,solver='lsqr',tol=.001).fit(scaler.transform(X),Y,sample_weight=weights)
        return {'name':name,'input':key,'scaler':scaler,'estimator':estimator,'alpha':alpha}
    estimator=ExtraTreesRegressor(n_estimators=72,max_depth=10,min_samples_leaf=5,max_features=.35,n_jobs=2,random_state=42)
    estimator.fit(X,Y,sample_weight=weights)
    return {'name':name,'input':key,'estimator':estimator}


def predict_geometry(model,compact,hog):
    if compact is None:return np.empty((0,4),dtype=np.float32)
    if model['name']=='median':return np.tile(model['delta'],(len(compact),1))
    X=hog if model['input']=='hog' else compact
    if 'scaler' in model:X=model['scaler'].transform(X)
    return model['estimator'].predict(X)


def measure_geometry(records, groups, deltas=None, strength=1.):
    best=[];near=[]
    for r,g in zip(records,groups):
        old=g['boxes'];gt=r['actual_box']
        new=old if deltas is None else [apply_correction(b,d,g['dims'],strength) for b,d in zip(old,deltas[g['stem']])]
        best.append(max((alpr.overlap_iou(gt,b) for b in new),default=0.0))
        near.extend(alpr.overlap_iou(gt,b) for a,b in zip(old,new) if alpr.overlap_iou(gt,a)>=.25)
    return {'images':len(best),'proposal_coverage_iou_0_5':sum(v>=.5 for v in best),'proposal_coverage_iou_0_7':sum(v>=.7 for v in best),
            'mean_best_iou':float(np.mean(best)),'mean_near_proposal_iou':float(np.mean(near))}


def choose_refiner(records,groups,out):
    # Every held-out image's correction is made by a refiner fitted on other images.
    folds=np.array_split(np.random.default_rng(20261129).permutation(len(groups)),5)
    oof={name:{} for name in GEOMETRY_MODELS}
    for k,test_ids in enumerate(folds,1):
        held=set(map(int,test_ids));train=[g for i,g in enumerate(groups) if i not in held]
        for name in GEOMETRY_MODELS:
            start=time.perf_counter();model=fit_geometry(name,train)
            for i in held:
                g=groups[i];oof[name][g['stem']]=predict_geometry(model,g['candidate_compact'],g['candidate_hog'])
            print(f'  Geometry fold {k}/5, {name}: {time.perf_counter()-start:.2f}s',flush=True)
    summary=[{'model':'original','strength':'identity',**measure_geometry(records,groups)}]
    for name in GEOMETRY_MODELS:
        for label,strength in BOX_STRENGTHS.items():
            summary.append({'model':name,'strength':label,**measure_geometry(records,groups,oof[name],strength)})
    # Stronger proposal IoU is the goal of this training-only stage. OCR selection
    # takes place later on validation; no OCR test labels determine refiner fitting.
    best=max(summary[1:],key=lambda r:(r['mean_best_iou'],r['proposal_coverage_iou_0_7'],r['mean_near_proposal_iou']))
    for r in summary:
        log(out,f"Training OOF geometry {r['model']}/{r['strength']}: mean best IoU={r['mean_best_iou']:.3f}; proposals IoU>=.7 {r['proposal_coverage_iou_0_7']}/{r['images']}.")
    write_json(out/'oof_geometry.json',{'results':summary,'selected_refiner':best,'selection_rule':'Maximize mean best per-image IoU in grouped training cross-validation, then IoU>=.7 coverage, then mean near-proposal IoU.'})
    write_csv(out/'oof_geometry.csv',summary)
    return fit_geometry(best['model'],groups),oof[best['model']],best


def make_alternative(c, box, text, score, variant, parent):
    return {'box':tuple(map(int,box)),'text':text,'ocr_score':float(score),'detector_score':float(c['detector_score']),
            'variant':variant,'parent_index':parent,'anchor_box':tuple(map(int,c['box'])),'anchor_text':c['text'],'anchor_ocr_score':float(c['ocr_score'])}


def generate_options(image,candidates,deltas,engine,variants=('soft','full')):
    dims=(image.shape[1],image.shape[0]); options=[]
    ocr_cache={tuple(c['box']):(c['text'],c['ocr_score']) for c in candidates}
    for i,(c,d) in enumerate(zip(candidates,deltas)):
        item={'original':make_alternative(c,c['box'],c['text'],c['ocr_score'],'original',i)}
        for name in variants:
            b=apply_correction(c['box'], d, dims, BOX_STRENGTHS[name])
            if b not in ocr_cache:ocr_cache[b]=recognize(image,b,engine,'raw_p04')
            txt,score=ocr_cache[b]; item[name]=make_alternative(c,b,txt,score,name,i)
        options.append(item)
    return options


def augment_records(records,model,engine,out,tag,oof=None):
    result=[]
    for i,r in enumerate(records,1):
        image=alpr.image_for(r['stem']); dims=(image.shape[1],image.shape[0]); start=time.perf_counter()
        if oof is not None:delta=oof[r['stem']]
        else:
            c,h=feature_batch(image,[x['box'] for x in r['candidates']]);delta=predict_geometry(model,c,h)
        options=generate_options(image,r['candidates'],delta,engine)
        result.append({'stem':r['stem'],'actual_box':r['actual_box'],'actual':r['actual'],'dims':dims,'options':options,
                       'extra_seconds':time.perf_counter()-start,'base_seconds':r.get('seconds',0)})
        if i%10==0 or i==len(records):log(out,f'{tag} refined OCR {i}/{len(records)} images.')
    write_json(out/f'{tag}_crop_options.json',result)
    return result


def available_items(options,mode):
    variants={'original':('original',),'soft':('soft',),'full':('full',),'union_soft':('original','soft'),
              'union_full':('original','full'),'union_both':('original','soft','full')}[mode]
    items=[]
    for parent in options:
        seen=set()
        for tag in variants:
            c=parent[tag]; key=(tuple(c['box']),c['text'])
            if key not in seen:items.append(c);seen.add(key)
    return items


def extended_features(items,dims):
    base=v2_features({'candidates':items},dims)
    if not len(items):return base
    extra=[]
    for c in items:
        text=c['text']; p=c['parent_index']; b=c['box']; a=c['anchor_box']; coll=[q for q in items if q['parent_index']==p]
        same_parents={q['parent_index'] for q in items if q['parent_index']!=p and text and q['text']==text}
        extra.append([int(c['variant']=='soft'),int(c['variant']=='full'),alpr.overlap_iou(b,a),np.log(b[2]/a[2]),np.log(b[3]/a[3]),
                      (b[0]+b[2]/2-a[0]-a[2]/2)/a[2],(b[1]+b[3]/2-a[1]-a[3]/2)/a[3],
                      c['anchor_ocr_score'],c['ocr_score']-c['anchor_ocr_score'],int(bool(text) and text==c['anchor_text']),
                      len(text)-len(c['anchor_text']),len(same_parents),sum(bool(text) and q['text']==text for q in coll)-int(bool(text)),
                      max(q['ocr_score'] for q in coll)-c['ocr_score']])
    return np.c_[base,np.asarray(extra,dtype=float)]


def fit_union_ranker(records,mode,kind):
    X=[];y=[];weights=[]
    for r in records:
        items=available_items(r['options'],mode)
        if not items:continue
        X.append(extended_features(items,r['dims']))
        y.extend(int(alpr.overlap_iou(r['actual_box'],c['box'])>=.5 and c['text']==r['actual']) for c in items)
        weights.extend([1./len(items)]*len(items))
    X=np.concatenate(X); y=np.asarray(y);w=np.asarray(weights)*len(y)/len(records)
    if kind=='logistic':
        scaler=StandardScaler().fit(X)
        estimator=LogisticRegression(C=.5,max_iter=1000,class_weight='balanced',random_state=42).fit(scaler.transform(X),y,sample_weight=w)
        return {'mode':mode,'kind':kind,'scaler':scaler,'estimator':estimator,'training_candidates':int(len(y)),'exact_candidates':int(y.sum())}
    estimator=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=7,min_samples_leaf=15,l2_regularization=2,class_weight='balanced',random_state=42)
    estimator.fit(X,y,sample_weight=w)
    return {'mode':mode,'kind':kind,'estimator':estimator,'training_candidates':int(len(y)),'exact_candidates':int(y.sum())}


def union_scores(model,items,dims):
    X=extended_features(items,dims)
    if 'scaler' in model:X=model['scaler'].transform(X)
    return model['estimator'].predict_proba(X)[:,1]


def v2_scores(v2,items,dims):
    if v2['selected']=='original_manual':return np.asarray([manual_score(c) for c in items])
    return ranker_scores(v2['selected'],v2['models'][v2['selected']],v2['scaler'],v2_features({'candidates':items},dims))


def choose_option(options,dims,config,v2,union_rankers):
    if not options:return None,None
    if config=='v2_max_across_crops':
        selected=None; best=-float('inf')
        for mode in ('original','soft','full'):
            items=available_items(options,mode)
            scores=v2_scores(v2,items,dims); j=int(np.argmax(scores))
            if float(scores[j])>best:selected,best=items[j],float(scores[j])
        return selected,best
    if config.startswith('v2_'):
        items=available_items(options,config[3:]);scores=v2_scores(v2,items,dims)
    else:
        model=union_rankers[config];items=available_items(options,model['mode']);scores=union_scores(model,items,dims)
    j=int(np.argmax(scores));return items[j],float(scores[j])


def metrics_for(records,config,v2,rankers,out):
    rows=[]
    for r in records:
        c,score=choose_option(r['options'],r['dims'],config,v2,rankers)
        iou=alpr.overlap_iou(r['actual_box'],c['box']) if c else 0.;text=c['text'] if c else ''
        all_items=available_items(r['options'],'union_both')
        rows.append({'file':r['stem']+'.jpg','actual':r['actual'],'predicted':text,'actual_box':r['actual_box'],'predicted_box':c['box'] if c else None,
                     'anchor_box':c['anchor_box'] if c else None,'variant':c['variant'] if c else None,'iou':iou,'localized':int(iou>=.5),'exact':int(iou>=.5 and text==r['actual']),
                     'text_only_exact':int(text==r['actual']),'char_similarity':similarity(text,r['actual']), 'rank_score':score,
                     'any_exact_original':int(any(alpr.overlap_iou(r['actual_box'],q['box'])>=.5 and q['text']==r['actual'] for q in available_items(r['options'],'original'))),
                     'any_exact_all_crops':int(any(alpr.overlap_iou(r['actual_box'],q['box'])>=.5 and q['text']==r['actual'] for q in all_items))})
    n=len(rows); localized=sum(r['localized'] for r in rows); exact=sum(r['exact'] for r in rows)
    metric={'configuration':config,'images':n,'localized':localized,'exact':exact,'localization_accuracy':localized/n,'exact_accuracy':exact/n,
            'mean_selected_iou':float(np.mean([r['iou'] for r in rows])),'mean_char_similarity':float(np.mean([r['char_similarity'] for r in rows])),
            'text_only_exact':sum(r['text_only_exact'] for r in rows),'selected_refined_count':sum(r['variant'] in BOX_STRENGTHS for r in rows)}
    write_csv(out/'runs'/config/'predictions.csv',rows);write_json(out/'runs'/config/'metrics.json',metric)
    log(out,f"{config}: validation exact {exact}/{n}, localized {localized}/{n}, mean IoU {metric['mean_selected_iou']:.3f}; selected refined boxes {metric['selected_refined_count']}.")
    return metric,rows


def crop_oracle(records,mode):
    exact=loc=0;ious=[]
    for r in records:
        items=available_items(r['options'],mode);gt=r['actual_box']; label=r['actual']
        loc+=any(alpr.overlap_iou(gt,c['box'])>=.5 for c in items)
        exact+=any(alpr.overlap_iou(gt,c['box'])>=.5 and c['text']==label for c in items)
        ious.append(max((alpr.overlap_iou(gt,c['box']) for c in items),default=0.))
    return {'mode':mode,'images':len(records),'oracle_exact':exact,'oracle_localized':loc,'mean_best_iou':float(np.mean(ious))}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir',type=Path,default=ROOT/'results/box_refinement_reproduced')
    ap.add_argument('--model-output',type=Path,default=ROOT/'models/box_refinement_reproduced/pipeline.joblib')
    args=ap.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'selection.json').exists():ap.error('Output directory already contains a completed study; choose a new directory.')
    write_json(out/'environment.json',get_environment())
    manifest=prepare_data.load_manifest();train=json.loads(TRAIN_CACHE.read_text())['records']
    valid=load_cached('validation__saved40_C0.1__raw_p04__h0.3.json')
    assert {r['stem'] for r in train}==set(manifest['train'][40:]); assert {r['stem'] for r in valid}==set(manifest['validation'])
    assert set(r['stem'] for r in train).isdisjoint(r['stem'] for r in valid)
    assert json.loads(TRAIN_CACHE.read_text())['model_sha256']==hashlib.sha256((ROOT/'models/plate_hog_svm.npz').read_bytes()).hexdigest()
    log(out,'Start box refinement. Fit on the same 80 extra training images; grouped out-of-fold corrections for new ranker fitting. Validation only; prior test and fresh reserve remain untouched.')
    cv2.setNumThreads(2);groups=build_groups(train,out); refiner,oof,geom=choose_refiner(train,groups,out)
    log(out,f"Selected refiner using training-only OOF IoU: {geom['model']}, preferred strength={geom['strength']}.")
    engine=make_ocr(); train_aug=augment_records(train,refiner,engine,out,'training_oof',oof=oof); valid_aug=augment_records(valid,refiner,engine,out,'validation')
    oracle_rows=[crop_oracle(valid_aug,m) for m in ('original','soft','full','union_soft','union_full','union_both')]
    write_json(out/'validation_crop_oracles.json',oracle_rows);write_csv(out/'validation_crop_oracles.csv',oracle_rows)
    for m in oracle_rows:log(out,f"Validation oracle with {m['mode']}: exact candidate {m['oracle_exact']}/{m['images']}; localization {m['oracle_localized']}/{m['images']}.")
    union_rankers={'union_best_logistic':fit_union_ranker(train_aug,'union_'+geom['strength'],'logistic'),
                   'union_both_logistic':fit_union_ranker(train_aug,'union_both','logistic'),
                   'union_both_boosted':fit_union_ranker(train_aug,'union_both','boosted')}
    write_json(out/'union_ranker_training.json',{k:{f:v[f] for f in ('mode','kind','training_candidates','exact_candidates')} for k,v in union_rankers.items()})
    v2=joblib.load(V2_MODEL);metrics=[];all_rows={}
    for cfg in ('v2_original','v2_soft','v2_full','v2_max_across_crops','union_best_logistic','union_both_logistic','union_both_boosted'):
        metric,rows=metrics_for(valid_aug,cfg,v2,union_rankers,out);metrics.append(metric);all_rows[cfg]=rows
    locked=max(metrics,key=lambda r:(r['exact'],r['localized'],r['mean_char_similarity']))
    before=all_rows['v2_original'];after=all_rows[locked['configuration']]
    assert sum(r['exact'] for r in before)==19, 'Unexpected baseline reproduction result.'
    paired={'both_exact':sum(a['exact'] and b['exact'] for a,b in zip(before,after)),
            'improved':sum(not a['exact'] and b['exact'] for a,b in zip(before,after)),
            'regressed':sum(a['exact'] and not b['exact'] for a,b in zip(before,after)),
            'both_incorrect':sum(not a['exact'] and not b['exact'] for a,b in zip(before,after))}
    write_json(out/'validation_summary.json',metrics);write_csv(out/'validation_summary.csv',metrics)
    write_json(out/'selection.json',{'winner':locked,'baseline':metrics[0],'paired_exact_match':paired,
        'refiner_selection':geom,'selection_rule':'Maximize validation combined exact matches; then localization count; then mean character similarity. Prefer the earlier configuration if tied.',
        'test_status':'No previous-test or reserve inference in this refinement study.'})
    model_path=args.model_output.resolve();model_path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({'refiner':refiner,'preferred_strength':geom['strength'],'selected_config':locked['configuration'],'v2':v2,'union_rankers':union_rankers},model_path)
    log(out,f"Locked on validation: {locked['configuration']}; exact {locked['exact']}/30; paired {paired}. All unsuccessful configurations retained.")


if __name__=='__main__':main()
