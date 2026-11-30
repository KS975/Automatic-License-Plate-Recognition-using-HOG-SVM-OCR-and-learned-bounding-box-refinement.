"""Generate publication-ready figures from the saved measurements (no inference)."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
COLORS={'blue':'#315D8C','green':'#2F847A','orange':'#C87535','gray':'#697386','red':'#B85D54'}
PREP_LABEL={'raw_p04':'Original\n4% padding','raw_p12':'Raw\n12% padding','clahe_p04':'CLAHE\n4% padding','otsu_p04':'Otsu\n4% padding'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,
                     'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
                     'axes.edgecolor':'#67727A','xtick.color':'#26313A','ytick.color':'#26313A'})


def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=240,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
    print(f'Saved {path.name}')


def rate_axes(ax):
    ax.set_ylim(0,108)
    ax.set_yticks(np.arange(0,101,20))
    ax.set_ylabel('Percent of images')
    ax.grid(axis='y',color='#E5E8EB',linewidth=.8)
    ax.set_axisbelow(True)


def add_bars(ax,x,series,width=.34,labels=None,counts=False):
    offsets=(np.arange(len(series))-(len(series)-1)/2)*width
    for delta,(legend,values,color) in zip(offsets,series):
        bars=ax.bar(x+delta,values,width*.92,color=color,label=legend,zorder=3)
        for index,(bar,v) in enumerate(zip(bars,values)):
            label=f'{v:.1f}%' if labels is None else labels[legend][index]
            ax.text(bar.get_x()+bar.get_width()/2,v+2.0,label,ha='center',va='bottom',fontsize=8.5,color='#24303B')


def plot_detector_grid(metrics,folder):
    rows=[m for m in metrics if m['stage']=='detector_grid']
    # The saved and refitted 40-image detectors are equivalent; preserve both in the table,
    # but suppress the redundant refit bar in the training-size figure.
    size=[next(m for m in rows if m['model']==name) for name in ('saved40_C0.1','train80_C0.1','train120_C0.1')]
    cgrid=[next(m for m in rows if m['model']==name) for name in ('train120_C0.01','train120_C0.1','train120_C1')]
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.55),sharey=True)
    for ax,rs,names,title in [(axes[0],size,['40','80','120'],'Training size (C = 0.1)'),(axes[1],cgrid,['0.01','0.1','1'],'Regularization (120 training images)')]:
        x=np.arange(3); rate_axes(ax)
        add_bars(ax,x,[('Localization',[100*m['localization_recall'] for m in rs],COLORS['blue']),('Full exact match',[100*m['end_to_end_accuracy'] for m in rs],COLORS['green'])],width=.36)
        ax.set_xticks(x,names); ax.set_title(title,pad=8)
    axes[1].set_ylabel(''); axes[0].set_xlabel('Training images'); axes[1].set_xlabel('SVM C')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.03),ncol=2,frameon=False)
    fig.tight_layout(rect=[0,0,1,.89])
    save(fig,folder/'01_detector_grid.png')


def plot_preprocessing(metrics,folder):
    keys=list(PREP_LABEL)
    gt=[next(m for m in metrics if m['run_id']=='E02_val_'+key) for key in keys]
    full=[next(m for m in metrics if m['run_id']==f'E03_{key}_original') for key in keys]
    fig,ax=plt.subplots(figsize=(8.2,3.55))
    x=np.arange(4); rate_axes(ax)
    series=[('OCR on annotated crop',[100*m['ocr_only_accuracy'] for m in gt],COLORS['blue']),('Full detector + OCR',[100*m['end_to_end_accuracy'] for m in full],COLORS['green'])]
    add_bars(ax,x,series,.35,labels={series[0][0]:[f"{m['ocr_only_exact']}/30" for m in gt],series[1][0]:[f"{m['exact_match']}/30" for m in full]})
    ax.set_xticks(x,[PREP_LABEL[k] for k in keys]); ax.legend(loc='upper center',bbox_to_anchor=(.5,1.16),ncol=2,frameon=False)
    fig.tight_layout(); save(fig,folder/'02_ocr_preprocessing.png')


def plot_test(result,folder):
    base=result['baseline']; selected=result['selected']
    fields=[('localization_recall','Plate\nlocalization'),('end_to_end_accuracy','Full exact\nmatch'),('top8_coverage','Top-8 proposal\ncoverage'),('mean_char_similarity','Mean character\nsimilarity')]
    fig,ax=plt.subplots(figsize=(8.35,3.7))
    x=np.arange(len(fields)); rate_axes(ax)
    add_bars(ax,x,[('Saved 40-image baseline',[100*base[field] for field,_ in fields],COLORS['gray']),('Validation-selected model',[100*selected[field] for field,_ in fields],COLORS['green'])],.36)
    ax.set_ylabel('Percent / normalized score (%)'); ax.set_xticks(x,[label for _,label in fields]);
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.15),ncol=2,frameon=False)
    fig.tight_layout(); save(fig,folder/'03_heldout_comparison.png')


def plot_errors(result,folder):
    correct=result['selected']['exact_match']; e=result['selected_error_categories']; p=result['paired_exact_match_transitions']
    counts=[correct,e['localized_wrong_text']['count'],e['proposal_present_but_wrong_selection']['count'],e['no_matched_proposal']['count']]
    names=['Correct location and text','Localized; text incorrect','Matched proposal; wrong selection','No matched proposal in top 8']
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.4),gridspec_kw={'width_ratios':[1.35,1]})
    ax=axes[0]; y=np.arange(4); bars=ax.barh(y,counts,color=[COLORS['green'],COLORS['orange'],COLORS['blue'],COLORS['red']],height=.62)
    ax.set_yticks(y,names,fontsize=8.5); ax.invert_yaxis(); ax.set_xlim(0,max(counts)+4); ax.set_title('Selected model: test outcomes')
    ax.set_xlabel('Images (n = 40)'); ax.grid(axis='x',color='#E5E8EB'); ax.set_axisbelow(True)
    for bar,v in zip(bars,counts): ax.text(v+.35,bar.get_y()+bar.get_height()/2,str(v),va='center',fontsize=9)
    ax=axes[1]; paired=[p[k]['count'] for k in ('both_exact','improved','regressed','neither_exact')]; y=np.arange(4)
    bars=ax.barh(y,paired,color=[COLORS['green'],COLORS['blue'],COLORS['red'],COLORS['gray']],height=.62)
    ax.set_yticks(y,['Both correct','Improved','Regressed','Both incorrect'],fontsize=8.5); ax.invert_yaxis(); ax.set_xlim(0,max(paired)+4)
    ax.set_xlabel('Images (n = 40)'); ax.set_title('Paired exact-match outcomes'); ax.grid(axis='x',color='#E5E8EB'); ax.set_axisbelow(True)
    for bar,v in zip(bars,paired): ax.text(v+.35,bar.get_y()+bar.get_height()/2,str(v),va='center',fontsize=9)
    fig.tight_layout(pad=1.3); save(fig,folder/'04_error_breakdown.png')


def plot_examples(out,result,folder):
    # Public benchmark examples. Selection describes errors after the test model is locked.
    # No plate predictions from these examples are used to tune the model.
    import cv2
    import alpr
    with (out/'runs/E05_test_selected/predictions.csv').open(encoding='utf-8',newline='') as f:
        rows={r['file']:r for r in csv.DictReader(f)}
    chosen=[]
    correct=next((r for r in rows.values() if int(r['exact_match'])),None)
    if correct: chosen.append(('Exact match',correct))
    for name,title in [('localized_wrong_text','Located; OCR incorrect'),('proposal_present_but_wrong_selection','Incorrect candidate selected'),('no_matched_proposal','No matched top-8 proposal')]:
        files=result['selected_error_categories'][name]['files']
        if files: chosen.append((title,rows[files[0]]))
    if len(chosen)<2: return []
    cols=2; nrows=(len(chosen)+cols-1)//cols
    fig,axes=plt.subplots(nrows,cols,figsize=(8.4,3.0*nrows),squeeze=False)
    sources=[]
    for ax in axes.flat: ax.axis('off')
    for ax,(title,row) in zip(axes.flat,chosen):
        img=alpr.image_for(Path(row['file']).stem)
        gt=json.loads(row['actual_box']); pred=json.loads(row['predicted_box']) if row['predicted_box'] else None
        # Make the annotations visible without changing the source image pixels outside the boxes.
        for box,col in [(gt,(40,160,40)),(pred,(30,120,240))]:
            if box:
                x,y,w,h=box
                cv2.rectangle(img,(x,y),(x+w,y+h),col,max(2,round(img.shape[1]/350)))
        boxes=[box for box in (gt,pred) if box]
        # Crop the displayed region around both boxes for legibility.
        left=min(b[0] for b in boxes); right=max(b[0]+b[2] for b in boxes)
        top=min(b[1] for b in boxes); bottom=max(b[1]+b[3] for b in boxes)
        dx=round(gt[2]*1.35); dy=round(gt[3]*2.0)
        display_crop=img[max(0,top-dy):min(img.shape[0],bottom+dy),max(0,left-dx):min(img.shape[1],right+dx)]
        ax.imshow(cv2.cvtColor(display_crop,cv2.COLOR_BGR2RGB)); ax.set_title(title+f" | IoU {float(row['iou']):.2f}",fontsize=10)
        ax.text(.5,-.04,row['file'],transform=ax.transAxes,fontsize=7.5,color=COLORS['gray'],ha='center')
        sources.append(row['file'])
    from matplotlib.lines import Line2D
    fig.legend([Line2D([0],[0],color='#28A028',lw=2.5),Line2D([0],[0],color='#F0781E',lw=2.5)],['Annotated plate box','Selected detector box'],loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=[0,.06,1,1],pad=.8); save(fig,folder/'05_test_examples.png')
    return sources


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results-dir',type=Path,default=ROOT/'results'/'experiments')
    ap.add_argument('--output-dir',type=Path,default=None)
    ap.add_argument('--skip-photo-examples',action='store_true',help='Generate charts without downloading benchmark photographs.')
    args=ap.parse_args(); out=args.results_dir.resolve(); folder=args.output_dir or out/'figures'
    metrics=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    final=json.loads((out/'final_test_comparison.json').read_text(encoding='utf-8'))
    plot_detector_grid(metrics,folder); plot_preprocessing(metrics,folder); plot_test(final,folder); plot_errors(final,folder)
    if not args.skip_photo_examples:
        sources=plot_examples(out,final,folder)
        if sources:
            (folder/'PHOTO_SOURCES.txt').write_text('Source: OpenALPR benchmarks US dataset, AGPL-3.0. Display regions cropped and boxes added for analysis.\nhttps://github.com/openalpr/benchmarks/tree/9790ed20d475be1e940a7e2a3f492a97c2ebed9b/endtoend/us\n'+'\n'.join(sources)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
