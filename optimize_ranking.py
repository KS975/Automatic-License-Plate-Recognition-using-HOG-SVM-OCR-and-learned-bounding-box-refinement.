"""Train candidate rankers on images unseen by the saved HOG detector.

Only the 80 extra training images provide labels to the rankers. All comparisons
use the existing 30-image validation set and the same raw OCR candidates from
the original 40-image detector. The prior test set is diagnostic history; no
fresh reserve predictions are made or used for model selection here.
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import alpr
import prepare_data
from run_experiments import make_ocr, find_candidates, recognize, similarity, write_json, write_csv, timestamp

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'optimization_v2'
CACHE=ROOT/'results'/'experiments'/'candidate_cache'
BASE_MODEL=ROOT/'models'/'plate_hog_svm.npz'
FEATURES=['detector_margin','ocr_confidence','text_length','length_in_5_8','digits_fraction','distance_to_7',
          'detector_gap','ocr_gap','detector_rank','ocr_rank','log_relative_area','width_fraction','height_fraction',
          'center_x','center_y','number_of_proposals','same_text_support','near_text_support','same_text_overlap_support']


def note(message):
    line=f'[{timestamp()}] {message}'
    print(line,flush=True)
    with (OUT/'progress_log.md').open('a',encoding='utf-8') as f:f.write('- '+line+'\n')


def oracle(records):
    a=b=selected=0
    for r in records:
        items=r['candidates']; actual=r['actual']; gt=r['actual_box']
        a+=any(alpr.overlap_iou(gt,c['box'])>=.5 for c in items)
        b+=any(alpr.overlap_iou(gt,c['box'])>=.5 and c['text']==actual for c in items)
        if items:
            c=max(items,key=manual_score)
            selected+=alpr.overlap_iou(gt,c['box'])>=.5 and c['text']==actual
    return {'images':len(records),'any_localization':a,'any_exact':b,'manual_exact':selected,
            'exact_selection_gap':b-selected,'localized_but_no_exact_candidate':a-b}


def manual_score(c):
    return c['detector_score']+0.7*c['ocr_score']+(.25 if 5<=len(c['text'])<=8 else -.75)


def load_cached(filename):
    return json.loads((CACHE/filename).read_text(encoding='utf-8'))['records']


def audit_candidate_limits(manifest):
    result={}
    for p in sorted(CACHE.glob('*.json')):
        if p.name.startswith(('validation__','test__')):
            result[p.stem]=oracle(json.loads(p.read_text(encoding='utf-8'))['records'])
    # Check if complementary detector proposals contain better candidates. This is an
    # oracle diagnostic only; it does not implement an inference-time label lookup.
    valsets=[load_cached(x+'.json') for x in ('validation__saved40_C0.1__raw_p04__h0.3','validation__train120_C0.01__raw_p04__h0.3','validation__train120_C0.1__raw_p04__h0.3','validation__train120_C1__raw_p04__h0.3')]
    for combo in [(0,1),(0,2),(0,3),(0,1,2,3)]:
        joined=[]
        for i,r in enumerate(valsets[0]):
            assert all(v[i]['stem']==r['stem'] for v in valsets)
            joined.append({**r,'candidates':sum([valsets[j][i]['candidates'] for j in combo],[])})
        result['validation_oracle_union_'+('_'.join(str(v) for v in combo))]=oracle(joined)
    used={alpr.annotation(s)[1] for key in ('train','validation','test','historical_test') for s in manifest[key]}
    distinct=[];seen=set()
    for stem in manifest['reserve']:
        label=alpr.annotation(stem)[1]
        if label not in used and label not in seen:
            seen.add(label);distinct.append(stem)
    result['untouched_reserve_count']=len(distinct)
    result['note']='Previous 40-image test outcomes are descriptive diagnostics; all ranker selection takes place on the 30 validation images. Reserve labels were inspected only for partition overlap; no reserve inference.'
    write_json(OUT/'candidate_ceiling.json',result)
    return result


def train_candidates(manifest):
    path=OUT/'ranker_training_candidates.json'
    ids=manifest['train'][40:]
    model_hash=hashlib.sha256(BASE_MODEL.read_bytes()).hexdigest()
    if path.exists():
        data=json.loads(path.read_text(encoding='utf-8'))
        if data['model_sha256']==model_hash and [r['stem'] for r in data['records']]==ids:
            return data['records']
    note(f'Generating candidate-level ranker training examples from {len(ids)} images not used to fit the saved 40-image detector.')
    assert set(ids).isdisjoint(alpr.manifest()['train'])
    hog=alpr.load_detector(BASE_MODEL); engine=make_ocr(); records=[]
    for i,stem in enumerate(ids,1):
        image=alpr.image_for(stem); box,actual=alpr.annotation(stem); start=time.perf_counter()
        cands=[]
        for b,s in find_candidates(image,hog,.30):
            text,confidence=recognize(image,b,engine,'raw_p04')
            cands.append({'box':b,'detector_score':s,'ocr_score':confidence,'text':text})
        records.append({'stem':stem,'actual_box':box,'actual':actual,'seconds':time.perf_counter()-start,'candidates':cands})
        if i%20==0 or i==len(ids):print(f'Generated {i}/{len(ids)} training images',flush=True)
    write_json(path,{'model_sha256':model_hash,'records':records})
    return records


def features(record,dims):
    items=record['candidates']; width,height=dims; n=len(items)
    if not items:return np.empty((0,len(FEATURES)),dtype=float)
    margins=[float(c['detector_score']) for c in items]; scores=[float(c['ocr_score']) for c in items]
    margin_ord=sorted(range(n),key=lambda i:margins[i],reverse=True); ocr_ord=sorted(range(n),key=lambda i:scores[i],reverse=True)
    rows=[]
    for i,c in enumerate(items):
        txt=c['text']; l=len(txt); x,y,w,h=c['box']
        match=[j for j,other in enumerate(items) if j!=i and txt and other['text']==txt]
        near=[j for j,other in enumerate(items) if j!=i and l>=4 and abs(len(other['text'])-l)<=1 and alpr.edit_distance(txt,other['text'])<=1]
        rows.append([margins[i],scores[i],l,int(5<=l<=8),sum(ch.isdigit() for ch in txt)/max(l,1),abs(l-7),
                     max(margins)-margins[i],max(scores)-scores[i],margin_ord.index(i)/max(n-1,1),ocr_ord.index(i)/max(n-1,1),
                     np.log(max(w*h/(width*height),1e-8)),w/width,h/height,(x+w/2)/width,(y+h/2)/height,n,
                     len(match),len(near),sum(alpr.overlap_iou(c['box'],items[j]['box']) for j in match)])
    return np.asarray(rows,dtype=float)


def targets(record):
    result=[]
    for c in record['candidates']:
        localized=alpr.overlap_iou(record['actual_box'],c['box'])>=.5
        correct=localized and c['text']==record['actual']
        result.append((int(localized),int(correct)))
    return np.asarray(result,dtype=int).reshape(-1,2)


def fit_rankers(records,dims):
    matrices=[features(r,dims[r['stem']]) for r in records]; labels=[targets(r) for r in records]
    X=np.concatenate(matrices); y=np.concatenate(labels)
    weights=np.concatenate([np.full(len(m),1/max(len(m),1)) for m in matrices])*len(X)/len(records)
    scaler=StandardScaler().fit(X); norm=scaler.transform(X)
    note(f'Training rankers on {len(X)} candidate boxes; {int(y[:,0].sum())} correct localizations and {int(y[:,1].sum())} exact-match candidates.')
    models={}
    logreg=LogisticRegression(C=.5,max_iter=1000,class_weight='balanced',random_state=42)
    logreg.fit(norm,y[:,1],sample_weight=weights); models['exact_logistic']=logreg
    loc=LogisticRegression(C=.5,max_iter=1000,class_weight='balanced',random_state=42)
    loc.fit(norm,y[:,0],sample_weight=weights)
    cond=LogisticRegression(C=.5,max_iter=1000,class_weight='balanced',random_state=42)
    cond.fit(norm[y[:,0]==1],y[y[:,0]==1,1],sample_weight=weights[y[:,0]==1]);models['two_stage_logistic']=(loc,cond)
    # Pairwise preference: exact matches first, localized incorrect text second,
    # wrong regions third. Equal-quality alternatives do not create training pairs.
    diffs=[]; preference=[]; pair_weights=[]; group_count=0
    for Xg,yg in zip(matrices,labels):
        if not len(Xg):continue
        Z=scaler.transform(Xg); quality=yg[:,0]+2*yg[:,1]; pairs=[]
        for i in range(len(Z)):
            for j in range(i+1,len(Z)):
                if quality[i]!=quality[j]:pairs.append((i,j))
        if not pairs:continue
        group_count+=1
        for i,j in pairs:
            d=Z[i]-Z[j]; label=int(quality[i]>quality[j]);
            diffs.extend([d,-d]);preference.extend([label,1-label]);pair_weights.extend([1/(2*len(pairs))]*2)
    pw=LogisticRegression(C=1.0,max_iter=1000,fit_intercept=False,random_state=42)
    pw.fit(np.asarray(diffs),np.asarray(preference),sample_weight=np.asarray(pair_weights)*len(diffs)/group_count);models['pairwise_logistic']=pw
    tree=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=7,min_samples_leaf=12,l2_regularization=2,class_weight='balanced',random_state=42)
    tree.fit(X,y[:,1],sample_weight=weights);models['shallow_boosted_ranker']=tree
    report={'images':len(records),'candidates':len(X),'localized_candidates':int(y[:,0].sum()),'exact_candidates':int(y[:,1].sum()),
            'images_with_any_exact_candidate':oracle(records)['any_exact'],'features':FEATURES,'pairwise_training_pairs':len(diffs)//2,'pairwise_groups':group_count}
    write_json(OUT/'ranker_training.json',report)
    return scaler,models


def ranker_scores(name,model,scaler,X):
    if name=='shallow_boosted_ranker':return model.predict_proba(X)[:,1]
    Z=scaler.transform(X)
    if name=='pairwise_logistic':return Z @ model.coef_[0]
    if name=='two_stage_logistic':return model[0].predict_proba(Z)[:,1]*model[1].predict_proba(Z)[:,1]
    return model.predict_proba(Z)[:,1]


def evaluate(name,records,dims,scaler,model):
    rows=[]
    for r in records:
        items=r['candidates']; start=time.perf_counter()
        if name=='original_manual':scores=np.asarray([manual_score(c) for c in items])
        elif items:scores=ranker_scores(name,model,scaler,features(r,dims[r['stem']]))
        else:scores=np.empty(0)
        idx=int(np.argmax(scores)) if len(scores) else None; selected=items[idx] if idx is not None else None
        elapsed=time.perf_counter()-start
        iou=alpr.overlap_iou(r['actual_box'],selected['box']) if selected else 0.; text=selected['text'] if selected else ''
        rows.append({'file':r['stem']+'.jpg','actual':r['actual'],'predicted':text,'predicted_box':selected['box'] if selected else None,'actual_box':r['actual_box'],
                     'iou':round(iou,6),'localized':int(iou>=.5),'exact':int(iou>=.5 and text==r['actual']),
                     'char_similarity':similarity(text,r['actual']),'rank_time_seconds':elapsed,'selected_score':float(scores[idx]) if idx is not None else None})
    n=len(rows); loc=sum(r['localized'] for r in rows); exact=sum(r['exact'] for r in rows)
    result={'ranker':name,'images':n,'localized':loc,'exact':exact,'localization_accuracy':loc/n,'exact_accuracy':exact/n,
            'mean_char_similarity':float(np.mean([r['char_similarity'] for r in rows])),'mean_ranking_seconds':float(np.mean([r['rank_time_seconds'] for r in rows]))}
    write_csv(OUT/'runs'/name/'predictions.csv',rows);write_json(OUT/'runs'/name/'metrics.json',result)
    note(f'{name}: validation localization {loc}/{n}, exact {exact}/{n}, character similarity {result["mean_char_similarity"]:.3f}.')
    return result


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'results'/'optimization_reproduced')
    parser.add_argument('--model-output',type=Path,default=ROOT/'models'/'optimization_reproduced'/'rankers.joblib')
    args=parser.parse_args()
    OUT=args.output_dir.resolve()
    OUT.mkdir(parents=True,exist_ok=True); note('Start candidate ranker experiment. Preserve all earlier results and leave the reserve unpredicted.')
    manifest=prepare_data.load_manifest(); audit=audit_candidate_limits(manifest)
    note(f'Validation original candidate oracle: {audit["validation__saved40_C0.1__raw_p04__h0.3"]["any_exact"]}/30 achievable if exact candidates were always selected. The 15 label-disjoint reserve images remain untouched by inference.')
    dims={k:(v['width'],v['height']) for k,v in json.loads((ROOT/'results/experiments/dataset_audit.json').read_text())['images'].items()}
    records=train_candidates(manifest); valid=load_cached('validation__saved40_C0.1__raw_p04__h0.3.json')
    assert set(r['stem'] for r in records)==set(manifest['train'][40:]); assert set(r['stem'] for r in valid)==set(manifest['validation'])
    assert set(r['stem'] for r in records).isdisjoint(r['stem'] for r in valid)
    scaler,models=fit_rankers(records,dims)
    summary=[evaluate('original_manual',valid,dims,scaler,None)]
    for name,model in models.items():summary.append(evaluate(name,valid,dims,scaler,model))
    winner=max(summary,key=lambda r:(r['exact'],r['localized'],r['mean_char_similarity']))
    write_json(OUT/'validation_summary.json',summary); write_csv(OUT/'validation_summary.csv',summary)
    model_path=args.model_output.resolve();model_path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({'feature_names':FEATURES,'scaler':scaler,'models':models,'selected':winner['ranker']},model_path)
    write_json(OUT/'selection.json',{'selected_for_validation':winner,'baseline':summary[0],'selection_rule':'Maximize validation exact count, then localization count, then character similarity; keep manual score if completely tied.',
                                     'ranker_training':'80 extra training images unseen by original detector','test_status':'No new test inference; reserve untouched.'})
    note(f'Validation winner: {winner["ranker"]}; {winner["exact"]}/{winner["images"]} exact. No new test/reserve predictions performed.')


if __name__=='__main__':main()
