"""Refine the provisional image split before training to avoid repeated plate labels.

Identical normalized strings are blocked across active partitions. This is a
conservative proxy for repeated vehicles; it does not prove scene independence.
The original training/validation lists and historical test are retained.
"""
from __future__ import annotations
import json
import random
from pathlib import Path
import alpr
import prepare_data

ROOT=Path(__file__).resolve().parent


def main():
    manifest=prepare_data.load_manifest()
    original=alpr.manifest()
    ids=sorted(stem for key in prepare_data.SPLIT_KEYS for stem in manifest[key])
    labels={stem:alpr.annotation(stem)[1] for stem in ids}
    train=list(original['train']); validation=list(original['validation']); historical=list(original['test']); test=[]
    original_sets=[{labels[stem] for stem in group} for group in (train,validation,historical)]
    assert not any(a&b for i,a in enumerate(original_sets) for b in original_sets[i+1:]), 'Original partitions contain matching labels'
    previous=set(train+validation+historical)
    remaining=[stem for stem in ids if stem not in previous]
    random.Random(manifest['split_seed']).shuffle(remaining)
    def fill(group,target,blocked,unique=False):
        own={labels[s] for s in group}
        for stem in list(remaining):
            if len(group)==target:
                break
            label=labels[stem]
            if label in blocked or (unique and label in own):
                continue
            group.append(stem); remaining.remove(stem); own.add(label)
        assert len(group)==target, f'Only {len(group)} eligible images for desired size {target}'
    fill(train,120,original_sets[1]|original_sets[2])
    train_labels={labels[s] for s in train}; historical_labels=original_sets[2]
    fill(validation,30,train_labels|historical_labels,unique=True)
    fill(test,40,train_labels|historical_labels|{labels[s] for s in validation},unique=True)
    active=(train,validation,test,historical)
    label_sets=[{labels[s] for s in group} for group in active]
    assert not any(a&b for i,a in enumerate(label_sets) for b in label_sets[i+1:])
    assert len(label_sets[2])==40
    manifest.update(train=train,validation=validation,test=test,historical_test=historical,reserve=remaining,
                    split_algorithm='Seeded image list; fill training then validation then test, blocking normalized label reuse across active splits; unique new validation/test labels.',
                    active_split_labels_disjoint=True)
    (ROOT/'manifest_expanded.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('Refined and locked split:',{key:len(manifest[key]) for key in prepare_data.SPLIT_KEYS})


if __name__=='__main__':
    main()
