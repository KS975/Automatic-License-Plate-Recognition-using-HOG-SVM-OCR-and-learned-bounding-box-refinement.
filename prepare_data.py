"""Download the pinned OpenALPR benchmark subset and verify it locally."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import alpr

ROOT = Path(__file__).resolve().parent
SPLIT_KEYS = ('train', 'validation', 'test', 'historical_test', 'reserve')


def load_manifest():
    data = json.loads((ROOT / 'manifest_expanded.json').read_text(encoding='utf-8'))
    ids = [stem for key in SPLIT_KEYS for stem in data[key]]
    assert len(ids) == len(set(ids)) == data['available_pairs'], 'Splits overlap or catalog is incomplete'
    assert data['train'][:40] == alpr.manifest()['train']
    assert data['validation'][:10] == alpr.manifest()['validation']
    assert data['historical_test'] == alpr.manifest()['test']
    return data


def download(workers=16, include_reserve=False):
    manifest = load_manifest()
    keys = SPLIT_KEYS if include_reserve else SPLIT_KEYS[:-1]
    ids = [stem for key in keys for stem in manifest[key]]
    source = ('https://raw.githubusercontent.com/openalpr/benchmarks/'
              + manifest['source_commit'] + '/endtoend/us/')
    alpr.DATA_DIR.mkdir(parents=True, exist_ok=True)

    def fetch(stem, extension):
        path = alpr.DATA_DIR / (stem + extension)
        if path.is_file() and path.stat().st_size > 0:
            return
        for attempt in range(4):
            try:
                request = urllib.request.Request(source + path.name, headers={'User-Agent':'ECEGR4750-alpr-research'})
                with urllib.request.urlopen(request, timeout=45) as response:
                    content = response.read()
                if not content or (extension == '.jpg' and not content.startswith(b'\xff\xd8')):
                    raise ValueError('Missing or invalid downloaded content')
                temporary = path.with_suffix(path.suffix + '.part')
                temporary.write_bytes(content)
                temporary.replace(path)
                return
            except Exception as exc:
                if attempt == 3:
                    raise RuntimeError(f'Could not download {path.name}') from exc
                time.sleep(attempt + 1)

    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(fetch, stem, ext): stem + ext for stem in ids for ext in ('.txt', '.jpg')}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
            except Exception as exc:
                failed.append({'file':jobs[job], 'error':str(exc)})
            if i % 40 == 0 or i == len(jobs):
                print(f'Downloaded / checked {i}/{len(jobs)} files', flush=True)
    if failed:
        raise RuntimeError(json.dumps(failed, indent=2))
    return audit(keys)


def audit(keys=SPLIT_KEYS[:-1]):
    manifest = load_manifest()
    entries = {}
    invalid = []
    digests = {}
    texts = {}
    for key in keys:
        for stem in manifest[key]:
            try:
                image = alpr.image_for(stem)
                (x,y,w,h), label = alpr.annotation(stem)
                if not (label and w > 0 and h > 0 and x >= 0 and y >= 0
                        and x+w <= image.shape[1] and y+h <= image.shape[0]):
                    raise ValueError(f'Invalid or out-of-bounds annotation: {(x,y,w,h)}, image {image.shape[:2]}')
                digest = hashlib.sha256((alpr.DATA_DIR / (stem+'.jpg')).read_bytes()).hexdigest()
                entries[stem] = {'split':key,'width':image.shape[1], 'height':image.shape[0], 'sha256':digest}
                digests.setdefault(digest, []).append((key,stem))
                texts.setdefault(label, []).append((key,stem))
            except Exception as exc:
                invalid.append({'split':key,'stem':stem,'error':str(exc)})
    def overlaps(groups):
        return [members for members in groups.values() if len({key for key,_ in members}) > 1]
    report = {'source_commit':manifest['source_commit'], 'catalog_pairs':manifest['available_pairs'],
              'split_seed':manifest['split_seed'], 'valid_images':dict(Counter(e['split'] for e in entries.values())),
              'invalid':invalid, 'cross_split_identical_image_groups':overlaps(digests),
              'cross_split_matching_label_groups':overlaps(texts), 'images':entries}
    output = ROOT / 'results' / 'experiments'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'dataset_audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='images'},indent=2),flush=True)
    if invalid:
        raise ValueError('Dataset audit found invalid entries. Review before running experiments.')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--include-reserve',action='store_true')
    parser.add_argument('--audit-only',action='store_true')
    args = parser.parse_args()
    if args.audit_only:
        audit(SPLIT_KEYS if args.include_reserve else SPLIT_KEYS[:-1])
    else:
        download(args.workers,args.include_reserve)


if __name__ == '__main__':
    main()
