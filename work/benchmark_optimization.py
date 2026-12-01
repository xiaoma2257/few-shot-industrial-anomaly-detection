"""Paired uncached end-to-end timing on held-out normal training images."""
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

BASE=Path(__file__).resolve().parent
os.environ.setdefault('TORCH_HOME',str(BASE/'cache/torch'))
sys.path.insert(0,str(BASE/'AnomalyDINO'))
import torch
import numpy as np
import faiss
from src.backbones import get_model,DINOv2Wrapper
from src.utils import limit_cpu_threads,dists2map,list_images
from src.post_eval import mean_top1p
from baseline import CATEGORIES,selections
from run_cached_experiments import bank_for

def query(model,path,indices,method):
    tensor,grid=model.prepare_image(str(path))
    with torch.inference_mode():
        batch=tensor.unsqueeze(0).to('cuda')
        if method=='official': late=model.model.get_intermediate_layers(batch)[0][0].float().cpu().numpy()
        else:
            outputs=model.model.get_intermediate_layers(batch,n=[8,11])
            early=outputs[0][0].float().cpu().numpy(); late=outputs[1][0].float().cpu().numpy()
    mask=DINOv2Wrapper.compute_background_mask(SimpleNamespace(layers=None),late,grid,threshold=10,masking_type=True)
    q=late[mask].copy(); faiss.normalize_L2(q); distances=indices[0].search(q,1)[0].ravel()/2
    if method=='fusion':
        q=early[mask].copy(); faiss.normalize_L2(q)
        distances=.5*distances+.5*indices[1].search(q,1)[0].ravel()/2
    values=np.zeros(len(mask)); values[mask]=distances
    score=float(mean_top1p(values)); amap=dists2map(values.reshape(grid),(tensor.shape[1],tensor.shape[2],3))
    return score,amap

if __name__=='__main__':
    limit_cpu_threads(4)
    root=BASE/'data/VisA_pytorch/1cls'; model=get_model('dinov2_vits14','cuda',smaller_edge_size=448)
    records=[]
    for cat in CATEGORIES:
        paths=[root/cat/'train/good'/n for n in list_images(root/cat/'train/good')][44:54]
        for shot in [1,8]:
            _,refs=selections(root,cat,shot,0)
            last,nlast=bank_for(BASE/'feature_cache',cat,refs)
            early,nearly=bank_for(BASE/'feature_cache_block8',cat,refs)
            indices=(last,early)
            for method in ['official','fusion']:
                for _ in range(5): query(model,paths[0],indices,method)
            timings={'official':[],'fusion':[]}; peaks={'official':0,'fusion':0}
            for i,path in enumerate(paths):
                methods=['official','fusion'] if i%2==0 else ['fusion','official']
                for method in methods:
                    np.random.seed(0); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter(); score,amap=query(model,path,indices,method); torch.cuda.synchronize()
                    timings[method].append(time.perf_counter()-start)
                    peaks[method]=max(peaks[method],torch.cuda.max_memory_allocated())
            for method in timings:
                records.append({'category':cat,'shot':shot,'method':method,'n_images':len(paths),
                    'mean_seconds':float(np.mean(timings[method])),'median_seconds':float(np.median(timings[method])),
                    'per_image_seconds':timings[method],'peak_torch_gpu_allocated_bytes':peaks[method],
                    'cpu_memory_bank_feature_bytes':nlast+(nearly if method=='fusion' else 0),
                    'paths':[str(p.relative_to(root)) for p in paths]})
            print(f'Benchmarked {cat} {shot}-shot',flush=True)
    result={'device':torch.cuda.get_device_name(0),'resolution':448,'faiss':'CPU, four threads',
            'warmup_per_method_and_category':5,'query_images':'10 held-out normal training images per category; excludes calibration and all candidate references',
            'includes':'PIL loading, geometric preprocessing, normalization, uncached GPU backbone extraction, CPU PCA masking, CPU FAISS exact search, image aggregation, map resize and Gaussian smoothing',
            'excludes':'reference bank construction, saving, evaluation; GPU value is PyTorch allocated, not total process memory',
            'paired_order':'alternating method order for each image','records':records}
    dest=BASE.parent/'outputs/optimization/uncached_benchmark.json'
    dest.write_text(json.dumps(result,indent=2),encoding='utf-8')
