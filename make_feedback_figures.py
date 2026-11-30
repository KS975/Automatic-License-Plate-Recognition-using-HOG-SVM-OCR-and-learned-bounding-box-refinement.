"""Build the professor-requested process diagram and measured experiment figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

import alpr
from compare_rankers import DEFAULT_MODEL, DEFAULT_OUTPUT, VALIDATION_CACHE, prepare_records, score_model
from optimize_ranking import manual_score
from predict_final import load_final_pipeline
from run_experiments import write_json

BLUE, GREEN, ORANGE, INK = '#315E9B', '#21806A', '#D68A43', '#183047'
LIGHT = '#EEF3F9'


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=230, bbox_inches='tight', pad_inches=.15, facecolor='white')
    plt.close(fig)


def pipeline_diagram(figures, family):
    fig, ax = plt.subplots(figsize=(10.8, 3.9), facecolor='white')
    ax.set_xlim(0, 10.8); ax.set_ylim(0, 3.9); ax.axis('off')
    w, h = 3.12, 1.11
    boxes = [(0.18, 2.53, '1  Input image', 'Color still image'),
             (3.84, 2.53, '2  HOG + linear SVM', 'Multiscale windows\nKeep up to 8 candidates'),
             (7.50, 2.53, '3  Extra Trees refiner', 'Original, 60% and 100%\ncorrected candidate boxes'),
             (7.50, .93, '4  RapidOCR', 'Read padded crops\ntext + OCR confidence'),
             (3.84, .93, '5  Candidate ranker', family + '\n33 inference features'),
             (0.18, .93, '6  Final prediction', 'Highest-ranked box\nand normalized text')]
    for i, (x, y, title, detail) in enumerate(boxes):
        face = '#E8F4EF' if i == 5 else LIGHT
        edge = GREEN if i == 5 else BLUE
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=.025,rounding_size=.08',
                    fc=face, ec=edge, lw=1.6))
        ax.text(x+w/2, y+.78, title, ha='center', va='center', fontsize=12.5, color=INK, weight='bold')
        ax.text(x+w/2, y+.36, detail, ha='center', va='center', fontsize=10.5, color=INK, linespacing=1.2)
    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=14, lw=1.5, color=BLUE))
    arrow((3.34,3.08),(3.78,3.08)); arrow((7.00,3.08),(7.44,3.08))
    arrow((9.06,2.49),(9.06,2.10)); arrow((7.45,1.49),(7.02,1.49)); arrow((3.78,1.49),(3.36,1.49))
    ax.plot([1.74,1.74],[.90,.43],color=GREEN,linestyle='--',lw=1.5)
    ax.add_patch(FancyArrowPatch((1.74,.43),(3.14,.43),arrowstyle='-|>',mutation_scale=12,lw=1.3,color=GREEN,linestyle='--'))
    ax.text(3.26,.43,'Evaluation only: compare prediction with annotated box and plate text.',va='center',fontsize=10.7,color=INK)
    save(fig, figures/'01_pipeline_block.png')


def rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def rect(ax, box, color, label=None, linewidth=2.2):
    x,y,w,h = box
    ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor=color,lw=linewidth))
    if label:
        ax.text(x,y-3,label,fontsize=8,va='bottom',ha='left',color='white',
                bbox={'fc':color,'ec':'none','pad':1.4},clip_on=True)


def padded_crop(image, box):
    x,y,w,h = box
    dx,dy = max(2,round(w*.04)),max(1,round(h*.04))
    return image[max(0,y-dy):min(image.shape[0],y+h+dy), max(0,x-dx):min(image.shape[1],x+w+dx)]


def zoom(ax, image, boxes, margin=.6):
    ax.imshow(rgb(image))
    x0=min(b[0] for b in boxes); y0=min(b[1] for b in boxes)
    x1=max(b[0]+b[2] for b in boxes); y1=max(b[1]+b[3] for b in boxes)
    dx,dy=margin*(x1-x0),margin*(y1-y0)
    ax.set_xlim(max(0,x0-dx),min(image.shape[1],x1+dx))
    ax.set_ylim(min(image.shape[0],y1+dy),max(0,y0-dy))


def pipeline_example(out, figures, ranker_path):
    validation = json.loads(VALIDATION_CACHE.read_text(encoding='utf-8'))
    bundle = load_final_pipeline(ranker_path)
    model = bundle['union_rankers']['union_both_final']
    cases = []
    for p in prepare_records(validation):
        if not p['items']: continue
        r = p['record']; scores = score_model(model, p['X'])
        j=int(np.argmax(scores)); c=p['items'][j]
        iou=alpr.overlap_iou(r['actual_box'],c['box'])
        if c['variant']=='original' or iou<.5 or c['text']!=r['actual']: continue
        originals=[q['original'] for q in r['options']]
        old=max(originals,key=manual_score)
        old_exact=alpr.overlap_iou(r['actual_box'],old['box'])>=.5 and old['text']==r['actual']
        anchor=r['options'][c['parent_index']]['original']
        initial_iou=alpr.overlap_iou(r['actual_box'],anchor['box'])
        key=(not old_exact, anchor['text']!=c['text'], iou-initial_iou)
        cases.append((key,r,p,c,anchor,old,float(scores[j]),iou,initial_iou))
    if not cases:
        raise RuntimeError('No successful refined validation example was found.')
    _,r,p,c,anchor,old,rank_score,iou,initial_iou=max(cases,key=lambda a:a[0])
    image=alpr.image_for(r['stem']); gt=r['actual_box']
    originals=[q['original'] for q in r['options']]
    evidence={'split':'development validation','file':r['stem']+'.jpg', 'annotation':{'box':gt,'text':r['actual']},
              'proposal_count':len(originals),'unique_crop_alternatives':len(p['items']), 'original_proposals':originals,
              'manual_baseline':old, 'selected_anchor':anchor, 'selected_prediction':c,
              'selected_ranker_score':rank_score, 'anchor_iou':initial_iou,'selected_iou':iou,
              'selection_note':'Illustrative successful validation case chosen after locking model; not a test-performance estimate.'}
    write_json(out/'pipeline_example.json',evidence)
    fig, axs=plt.subplots(2,3,figsize=(12.4,6.15),facecolor='white')
    fig.subplots_adjust(left=.02,right=.98,top=.93,bottom=.06,wspace=.14,hspace=.37)
    for ax in axs.flat: ax.axis('off')
    def title(ax,text):ax.set_title(text,loc='left',weight='bold',color=INK,fontsize=12.5,pad=6)
    axs[0,0].imshow(rgb(image));title(axs[0,0],'1  Original benchmark image')
    axs[0,1].imshow(rgb(image));title(axs[0,1],f'2  {len(originals)} SVM proposals')
    for i,q in enumerate(originals):
        color=ORANGE if i==c['parent_index'] else BLUE
        rect(axs[0,1],q['box'],color,linewidth=2.2 if i==c['parent_index'] else 1.25)
    zoom(axs[0,2],image,[anchor['box'],c['box']],.45);title(axs[0,2],'3  Learned box correction')
    rect(axs[0,2],anchor['box'],ORANGE,linewidth=2.0);rect(axs[0,2],c['box'],GREEN,linewidth=2.2)
    axs[0,2].text(.01,-.08,'Orange: original   Green: refined',transform=axs[0,2].transAxes,fontsize=9.5,color=INK)
    axs[1,0].imshow(rgb(padded_crop(image,anchor['box'])));title(axs[1,0],'4  OCR on original crop')
    axs[1,0].text(.5,-.08,f"{anchor['text'] or '(empty)'}  |  confidence {anchor['ocr_score']:.2f}",transform=axs[1,0].transAxes,ha='center',fontsize=11,color=INK)
    axs[1,1].imshow(rgb(padded_crop(image,c['box'])));title(axs[1,1],'5  OCR on refined crop')
    axs[1,1].text(.5,-.08,f"{c['text']}  |  confidence {c['ocr_score']:.2f}",transform=axs[1,1].transAxes,ha='center',fontsize=11,color=INK)
    zoom(axs[1,2],image,[c['box'],gt],1.15);title(axs[1,2],'6  Ranker-selected prediction')
    rect(axs[1,2],c['box'],GREEN,linewidth=2.2)
    axs[1,2].text(.5,-.08,f"{c['text']}  |  IoU {iou:.2f}  |  exact match",transform=axs[1,2].transAxes,ha='center',fontsize=10.5,color=GREEN,weight='bold')
    save(fig,figures/'02_pipeline_example.png')
    manifest=json.loads((Path(__file__).resolve().parent/'manifest_expanded.json').read_text())
    (figures/'PHOTO_SOURCES.txt').write_text('Illustrative development image: '+r['stem']+'.jpg\n'
        'Source: https://github.com/openalpr/benchmarks/tree/'+manifest['source_commit']+'/endtoend/us\n'
        'OpenALPR benchmarks, AGPL-3.0. Photo cropped and annotated for educational evaluation.\n'
        'See ../../../THIRD_PARTY_NOTICES.md and ../../../OPENALPR_LICENSE.txt.\n',encoding='utf-8')


def ranker_figure(out,figures):
    best=json.loads((out/'family_best.json').read_text()); labels=['Logistic\nregression','Random\nforest','Histogram\nboosting']
    x=np.arange(3); width=.33
    fig,axs=plt.subplots(1,2,figsize=(10.8,3.55),facecolor='white');fig.subplots_adjust(wspace=.33,bottom=.20,top=.85)
    for ax in axs:ax.set_ylim(0,113);ax.set_xticks(x,labels);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.set_ylabel('Percent')
    for side,metric1,metric2,title1,label1,label2 in [
        (0,'exact_accuracy','localization_accuracy','Image-level accuracy','Full exact match','Localized'),
        (1,'candidate_average_precision','candidate_f1_at_0_5','Candidate classification','Average precision','F1 at 0.5')]:
        ax=axs[side];ax.set_title(title1,weight='bold',color=INK,fontsize=12)
        for pos,key,color,label in [(x-width/2,metric1,BLUE,label1),(x+width/2,metric2,GREEN,label2)]:
            bars=ax.bar(pos,[100*r[key] for r in best],width,color=color,label=label)
            for b,r in zip(bars,best):ax.text(b.get_x()+b.get_width()/2,b.get_height()+1,f'{100*r[key]:.1f}',ha='center',fontsize=9,color=INK)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,1.19),ncol=2,fontsize=8.5,frameon=False)
    save(fig,figures/'03_ranker_comparison.png')


def hyperparameter_figure(out,figures):
    rows=json.loads((out/'validation_grid.json').read_text()); fig,axs=plt.subplots(1,3,figsize=(10.7,3.5),facecolor='white')
    fig.subplots_adjust(wspace=.38,bottom=.22,top=.82)
    for ax, family, key, title in [(axs[0],'LogisticRegression','C','Logistic regression'),(axs[2],'HistGradientBoosting','max_leaf_nodes','Histogram boosting')]:
        vals=sorted((r for r in rows if r['family']==family),key=lambda r:r['parameters'][key])
        x=np.arange(len(vals));bars=ax.bar(x,[r['exact'] for r in vals],color=BLUE if family=='LogisticRegression' else GREEN,width=.60)
        ax.set_xticks(x,[str(r['parameters'][key]) for r in vals]);ax.set_xlabel(key.replace('_',' '));ax.set_ylabel('Exact / 30');ax.set_ylim(0,30)
        ax.set_title(title,weight='bold',color=INK,fontsize=11.2);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        for b,r in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,b.get_height()+.35,str(r['exact']),ha='center',fontsize=11,color=INK)
    rf=[r for r in rows if r['family']=='RandomForest'];trees=[50,100,200];depths=[4,8,12]
    matrix=np.empty((3,3)); ax=axs[1]
    for i,d in enumerate(depths):
        for j,t in enumerate(trees):matrix[i,j]=next(r['exact'] for r in rf if r['parameters']['max_depth']==d and r['parameters']['n_estimators']==t)
    ax.imshow(matrix,cmap='Blues',vmin=20,vmax=26);ax.set_xticks(range(3),trees);ax.set_yticks(range(3),depths);ax.set_xlabel('Number of trees');ax.set_ylabel('Max depth');ax.set_title('Random forest',weight='bold',color=INK,fontsize=11.2)
    for i in range(3):
        for j in range(3):ax.text(j,i,f'{matrix[i,j]:.0f}/30',ha='center',va='center',color=INK,fontsize=11,weight='bold')
    save(fig,figures/'04_hyperparameter_grid.png')


def fresh_figure(out,figures):
    data=json.loads((out/'fresh_test_comparison.json').read_text());rows=data['results'];x=np.arange(len(rows));w=.34
    fig,ax=plt.subplots(figsize=(8.2,3.6),facecolor='white');fig.subplots_adjust(left=.10,right=.98,bottom=.23,top=.85)
    for positions,key,count,color,label in [(x-w/2,'exact_accuracy','exact',BLUE,'Full exact match'),(x+w/2,'localization_accuracy','localized',GREEN,'Localization')]:
        bars=ax.bar(positions,[100*r[key] for r in rows],w,color=color,label=label)
        for b,r in zip(bars,rows): ax.text(b.get_x()+b.get_width()/2,b.get_height()+1.4,f'{r[count]}/15',ha='center',fontsize=10,color=INK)
    ax.set_ylim(0,116);ax.set_xticks(x,['V1 manual','V2 logistic','V3 boosted','Selected ranker']);ax.set_ylabel('Accuracy (%)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='upper center',ncol=2,frameon=False);ax.set_title('Same 15 fresh reserve images',weight='bold',color=INK,fontsize=12.5)
    save(fig,figures/'05_fresh_test.png')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--results-dir',type=Path,default=DEFAULT_OUTPUT)
    ap.add_argument('--ranker',type=Path,default=DEFAULT_MODEL);ap.add_argument('--skip-photo-example',action='store_true');args=ap.parse_args()
    out=args.results_dir.resolve();figures=out/'figures';figures.mkdir(parents=True,exist_ok=True)
    chosen=json.loads((out/'selection.json').read_text())['selected']
    family={'HistGradientBoosting':'Histogram boosting','LogisticRegression':'Logistic regression','RandomForest':'Random forest'}[chosen['family']]
    pipeline_diagram(figures,family)
    if not args.skip_photo_example:pipeline_example(out,figures,args.ranker)
    ranker_figure(out,figures);hyperparameter_figure(out,figures);fresh_figure(out,figures)
    print(f'Wrote measured figures to {figures}')


if __name__=='__main__':main()
