"""Single-product-image demo with the fixed fusion or unchanged official scorer."""
import argparse
import json
import os
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent
os.environ['TORCH_HOME']=str(BASE/'cache/torch')
sys.path.insert(0,str(BASE/'AnomalyDINO'))
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.backbones import get_model
from src.utils import limit_cpu_threads
from baseline import load,selections
from run_cached_experiments import bank_for
from benchmark_optimization import query
from cuda_exact_search import CudaExactIndex

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--image',required=True);p.add_argument('--category',required=True)
    p.add_argument('--shot',type=int,default=1,choices=[1,2,4,8]);p.add_argument('--seed',type=int,default=0,choices=[0,1,2])
    p.add_argument('--method',choices=['official','fusion'],default='fusion');p.add_argument('--out',default='outputs/optimization_demo')
    p.add_argument('--search',choices=['cpu','cuda'],default='cpu',help='Exhaustive nearest-neighbor backend')
    p.add_argument('--cuda-tile',type=int,choices=[2048,8192],default=8192,
                   help='Bank vectors per CUDA tile. 2048 reduces peak allocations.')
    a=p.parse_args()
    root=BASE/'data/VisA_pytorch/1cls';folder=BASE.parent/'outputs/optimization'/a.method/f'{a.category}_{a.shot}shot_seed{a.seed}'
    metrics=json.loads((folder/'metrics.json').read_text())
    _,refs=selections(root,a.category,a.shot,a.seed);assert metrics['references']==[r.name for r in refs]
    limit_cpu_threads(4);np.random.seed(a.seed);torch.manual_seed(a.seed)
    model=get_model('dinov2_vits14','cuda',smaller_edge_size=448)
    last,_=bank_for(BASE/'feature_cache',a.category,refs)
    early,_=bank_for(BASE/'feature_cache_block8',a.category,refs) if a.method=='fusion' else (None,0)
    if a.search=='cuda':
        torch.set_float32_matmul_precision('highest')
        last=CudaExactIndex(last, chunk_size=a.cuda_tile)
        if early is not None: early=CudaExactIndex(early, chunk_size=a.cuda_tile)
    image=Path(a.image);score,amap=query(model,image,(last,early),a.method)
    threshold=metrics['threshold'];decision='NG' if score>threshold else 'OK'
    dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
    name=f'{a.method}_{a.category}_{a.shot}shot_seed{a.seed}_{image.parent.name}_{image.stem}'
    result={'image':str(image),'method':a.method,'category':a.category,'shot':a.shot,'seed':a.seed,
            'score':score,'threshold':threshold,'decision':decision,'references':metrics['references'],'resolution':448,'search_backend':a.search}
    if a.search=='cuda': result['cuda_tile']=a.cuda_tile
    (dest/(name+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8');np.save(dest/(name+'_map.npy'),amap)
    x=load(image);assert x.shape[:2]==amap.shape
    fig,axs=plt.subplots(1,2,figsize=(10,5));axs[0].imshow(x);axs[0].set_title('Input product image')
    axs[1].imshow(x);heat=axs[1].imshow(amap,cmap='turbo',vmin=0,vmax=.5,alpha=.65)
    axs[1].set_title(f'{a.method}: {decision}\nscore={score:.4f}; threshold={threshold:.4f}')
    for ax in axs:ax.axis('off')
    fig.colorbar(heat,ax=axs[1],fraction=.046);fig.tight_layout();fig.savefig(dest/(name+'.png'),dpi=180)
    print(json.dumps(result),flush=True)
