"""Compute descriptive diagnostics from saved per-image test records."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT=Path(__file__).resolve().parent


def rows_at(out,run):
    with (out/'runs'/run/'predictions.csv').open(encoding='utf-8',newline='') as f:
        return {r['file']:r for r in csv.DictReader(f)}


def wilson(k,n,z=1.959963984540054):
    p=k/n; den=1+z*z/n; center=(p+z*z/(2*n))/den
    margin=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [center-margin,center+margin]


def outcomes(rows,oracle):
    n=len(rows)
    exact=sum(int(r['exact_match']) for r in rows.values())
    loc=sum(int(r['detected_iou_0_5']) for r in rows.values())
    coverage=sum(int(r['top8_coverage']) for r in rows.values())
    errors=[name for name,r in rows.items() if not int(r['exact_match'])]
    return {'images':n,'exact':exact,'localized':loc,'top8_covered':coverage,
            'correct':exact,'localized_wrong_text':loc-exact,
            'proposal_present_but_wrong_selection':coverage-loc,
            'no_matched_proposal':n-coverage,'failures_where_annotated_crop_ocr_succeeded':sum(int(oracle[f]['ocr_only_exact']) for f in errors),
            'pipeline_failures':len(errors),'median_selected_iou':median(float(r['iou']) for r in rows.values()),
            'mean_selected_iou':mean(float(r['iou']) for r in rows.values()),
            'mean_best_proposal_iou':mean(float(r['top8_iou']) for r in rows.values()),
            'exact_match_wilson95':wilson(exact,n),'localization_wilson95':wilson(loc,n)}


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--results-dir',type=Path,default=ROOT/'results'/'experiments'); args=ap.parse_args()
    out=args.results_dir
    base=rows_at(out,'E05_test_baseline'); new=rows_at(out,'E05_test_selected'); oracle=rows_at(out,'E06_test_oracle_raw')
    assert base.keys()==new.keys()==oracle.keys()
    before=outcomes(base,oracle); after=outcomes(new,oracle)
    paired={k:0 for k in ('both_localized','gained_localization','lost_localization','neither_localized')}
    for key,a in base.items():
        b=new[key]; paired[{(1,1):'both_localized',(0,1):'gained_localization',(1,0):'lost_localization',(0,0):'neither_localized'}[(int(a['detected_iou_0_5']),int(b['detected_iou_0_5']))]]+=1
    result={'baseline':before,'selected':after,'paired_localization':paired,'oracle_exact':sum(int(r['ocr_only_exact']) for r in oracle.values()),
            'note':'Descriptive post-test diagnostics only; no changes to the validation-selected model. Wilson intervals assume independent samples and are indicative given the limited dataset.'}
    (out/'diagnostics.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
