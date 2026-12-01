"""Exact FAISS scoring of frozen features; fixed block-distance fusion experiment."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'AnomalyDINO'))
import torch
import numpy as np
import faiss
from src.backbones import DINOv2Wrapper
from src.post_eval import mean_top1p
from src.utils import limit_cpu_threads,list_images
from baseline import CATEGORIES,selections
from run_course_dino import evaluate

COMPONENTS={}


def bank_for(cache,cat,refs):
    features=np.concatenate([np.load(cache/cat/'reference_pool'/f'{p.stem}_angle{angle}.npy')
        for p in refs for angle in range(0,360,45)]).astype(np.float32)
    faiss.normalize_L2(features)
    index=faiss.IndexFlatL2(features.shape[1]); index.add(features)
    return index,features.nbytes


def infer(cache,early,cat,group,path,grid,indices,weight):
    key=(cat,group,path.stem)
    record=COMPONENTS.setdefault(key,{})
    if 'mask' not in record:
        features=np.load(cache/cat/group/f'{path.stem}_angle0.npy')
        # Mask always comes from the final block, including the early-only ablation.
        record['mask']=DINOv2Wrapper.compute_background_mask(SimpleNamespace(layers=None),features,grid,threshold=10,masking_type=True)
    mask=record['mask']
    if weight<1 and 'last' not in record:
        selected=np.load(cache/cat/group/f'{path.stem}_angle0.npy')[mask].copy()
        faiss.normalize_L2(selected)
        record['last']=indices[0].search(selected,1)[0].ravel()/2
    if weight>0 and 'early' not in record:
        early_features=np.load(early/cat/group/f'{path.stem}_angle0.npy')[mask].copy()
        faiss.normalize_L2(early_features)
        record['early']=indices[1].search(early_features,1)[0].ravel()/2
    d=record['early'] if weight==1 else record['last'] if weight==0 else (1-weight)*record['last']+weight*record['early']
    values=np.zeros(len(mask),dtype=float); values[mask]=d
    return float(mean_top1p(values)),values.reshape(grid)


def main(a):
    limit_cpu_threads(4)
    cache=BASE/'feature_cache'; early=BASE/'feature_cache_block8'; root=BASE/'data/VisA_pytorch/1cls'
    metadata=json.loads((cache/'manifest.json').read_text())
    lookup={(e['category'],e['group'],Path(e['source']).stem):tuple(e['grid']) for e in metadata['entries']}
    if any(m!='official' for m in a.methods):
        assert (early/'manifest.json').exists(), 'Earlier-block cache is not complete'
    parity=[]
    for shot in a.shots:
      for seed in a.seeds:
       for cat in a.categories:
        COMPONENTS.clear()
        cal,refs=selections(root,cat,shot,seed)
        bank_start=time.perf_counter()
        index_last,bytes_last=bank_for(cache,cat,refs)
        index_early,bytes_early=bank_for(early,cat,refs) if any(m!='official' for m in a.methods) else (None,0)
        bank_seconds=time.perf_counter()-bank_start
        for method in a.methods:
            weight={'official':0.,'fusion':.5,'early':1.}[method]
            dest=BASE.parent/'outputs/optimization'/method/f'{cat}_{shot}shot_seed{seed}'
            if (dest/'metrics.json').exists(): continue
            dest.mkdir(parents=True,exist_ok=True)
            indices=(index_last,index_early)
            np.random.seed(seed)
            cal_scores={}
            for path in cal:
                grid=lookup[cat,'calibration',path.stem]
                cal_scores[path.name]=infer(cache,early,cat,'calibration',path,grid,indices,weight)[0]
            threshold=float(np.percentile(list(cal_scores.values()),95))
            np.random.seed(seed)
            scores={}; scoring_times=[]
            for kind in ['bad','good']:
                for name in list_images(root/cat/'test'/kind):
                    path=root/cat/'test'/kind/name
                    grid=lookup[cat,'test_'+kind,path.stem]
                    start=time.perf_counter()
                    score,patch=infer(cache,early,cat,'test_'+kind,path,grid,indices,weight)
                    scoring_times.append(time.perf_counter()-start)
                    scores[f'{kind}/{name}']=score
                    folder=dest/f'anomaly_maps/seed={seed}'/cat/'test'/kind; folder.mkdir(parents=True,exist_ok=True)
                    np.save(folder/(path.stem+'.npy'),patch)
            if method=='official' and shot==1:
                old=BASE.parent/'outputs/anomalydino'/f'{cat}_1shot_seed{seed}'
                rows=list(csv.DictReader((old/'predictions.csv').open(encoding='utf-8')))
                error=max(abs(float(r['score'])-scores[r['path']]) for r in rows)
                assert error<2e-5, f'Cache parity failed {cat} seed{seed}: {error}'
                old_metrics=json.loads((old/'metrics.json').read_text())
                assert abs(threshold-old_metrics['threshold'])<2e-5
                parity.append({'category':cat,'seed':seed,'max_image_score_difference':error,'threshold_difference':abs(threshold-old_metrics['threshold'])})
            metrics=evaluate(root,dest,cat,scores,threshold,seed)
            metrics.update(category=cat,shot=shot,seed=seed,method=method,earlier_layer_weight=weight,
                layers_zero_based=[8,11] if method=='fusion' else [8] if method=='early' else [11],
                threshold=threshold,calibration_scores=cal_scores,calibration_files=[p.name for p in cal],references=[p.name for p in refs],
                cached_scoring_seconds_mean=float(np.mean(scoring_times)),
                timing_scope='cached scoring; component distances and masks may be reused across ablations; EXCLUDES backbone extraction; these times are NOT comparable between methods; use uncached_benchmark.json',
                memory_bank_feature_bytes=bytes_last+bytes_early if method=='fusion' else bytes_early if method=='early' else bytes_last,
                joint_bank_build_seconds=bank_seconds,resolution=448,preprocess='agnostic',backbone='frozen dinov2_vits14',
                mask_source='final block 11, unchanged official PCA',image_score='official mean of top 1% patch distances')
            (dest/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
            print(f'{method} {cat} shot{shot} seed{seed}: image={metrics["image_auroc"]:.5f}, pixel={metrics["pixel_auroc"]:.5f}',flush=True)
        del index_last,index_early
    if parity:
        (BASE.parent/'outputs/optimization/cache_parity.json').write_text(json.dumps(parity,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--shots',nargs='+',type=int,default=[1])
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]); p.add_argument('--categories',nargs='+',default=CATEGORIES)
    p.add_argument('--methods',nargs='+',choices=['official','fusion','early'],default=['official','fusion','early'])
    main(p.parse_args())
