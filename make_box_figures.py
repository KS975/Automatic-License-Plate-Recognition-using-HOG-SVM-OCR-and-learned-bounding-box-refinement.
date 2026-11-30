"""Plot measured validation and grouped training results for box refinement."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/box_refinement'
FIG=OUT/'figures'
BLUE='#315d8c'; GREEN='#287e74'; ORANGE='#be733b'; GRAY='#6b7582'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})


def save(fig,name):
    FIG.mkdir(parents=True,exist_ok=True);fig.tight_layout(pad=1.2)
    fig.savefig(FIG/name,dpi=240,bbox_inches='tight',pad_inches=.12);plt.close(fig)


def main():
    selection=json.loads((OUT/'selection.json').read_text());v2=json.loads((ROOT/'results/optimization_v2/selection.json').read_text())
    stages=[v2['baseline'],v2['selected_for_validation'],selection['winner']]
    x=np.arange(3); fig,ax=plt.subplots(figsize=(8.0,3.9)); bars=[]
    for name,field,color,shift in [('Plate localization','localized',BLUE,-.18),('Full exact match','exact',GREEN,.18)]:
        values=[100*s[field]/s['images'] for s in stages]
        b=ax.bar(x+shift,values,.32,color=color,label=name)
        for bar,s,value in zip(b,stages,values):ax.text(bar.get_x()+bar.get_width()/2,value+1.6,f"{s[field]}/{s['images']}\n{value:.1f}%",ha='center',va='bottom',fontsize=9)
    ax.set_xticks(x,['Original HOG + OCR','Learned ranking (v2)','Box refinement (v3)']);ax.set_ylim(0,119);ax.set_yticks(np.arange(0,101,20));ax.set_ylabel('Validation accuracy (%)');ax.grid(axis='y',alpha=.22)
    ax.legend(loc='upper left',bbox_to_anchor=(0,1.04),ncol=2,frameon=False)
    ax.text(.5,-.19,'Same 30 development images in all three stages; not an independent test.',transform=ax.transAxes,ha='center',fontsize=8,color='#444444')
    save(fig,'01_validation_progress.png')
    geometry=json.loads((OUT/'oof_geometry.json').read_text())['results'];methods=['median','ridge_compact','ridge_hog','extra_trees'];labels=['Median delta','Ridge (appearance)','Ridge (HOG)','Extra Trees'];x=np.arange(len(methods))
    fig,ax=plt.subplots(figsize=(8.1,3.65));base=geometry[0]['mean_best_iou']
    ax.axhline(base,color=GRAY,linestyle='--',linewidth=1.6,label=f'Unrefined: {base:.3f}')
    for strength,offset,color,label in [('soft',-.18,BLUE,'60% correction'),('full',.18,GREEN,'100% correction')]:
        vals=[next(r['mean_best_iou'] for r in geometry if r['model']==m and r['strength']==strength) for m in methods]
        bars=ax.bar(x+offset,vals,.31,color=color,label=label)
        for bar,value in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,value+.012,f'{value:.3f}',ha='center',fontsize=8.5)
    ax.set_xticks(x,labels);ax.set_ylim(0,1.06);ax.set_ylabel('Mean best proposal IoU');ax.grid(axis='y',alpha=.2);ax.legend(ncol=3,loc='upper center',frameon=False)
    ax.text(.5,-.17,'Five-fold image-group cross-validation on 80 training images.',transform=ax.transAxes,ha='center',fontsize=8,color='#444444')
    save(fig,'02_geometry_cross_validation.png')
    rows=json.loads((OUT/'validation_summary.json').read_text());labels=['V2 original','60% correction + V2','Full correction + V2','Max V2 score across crops','Original + full, logistic','All crops, logistic','All crops, boosted']
    fig,ax=plt.subplots(figsize=(8.5,4.3));y=np.arange(len(rows));values=[r['exact'] for r in rows];colors=[GRAY]+[BLUE]*5+[GREEN]
    bars=ax.barh(y,values,color=colors,height=.63);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,31);ax.set_xlabel('Fully correct plates (of 30)');ax.set_xticks(np.arange(0,31,5));ax.grid(axis='x',alpha=.2)
    for bar,r in zip(bars,rows):ax.text(r['exact']+.4,bar.get_y()+bar.get_height()/2,f"{r['exact']}/30",va='center',fontsize=9)
    save(fig,'03_refinement_ablation.png')
    print(f'Wrote figures to {FIG.relative_to(ROOT)}')


if __name__=='__main__':main()
