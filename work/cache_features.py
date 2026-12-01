"""Cache frozen raw backbone features for subsequent controlled improvements.
No calibration features are placed in reference directories or memory banks.
"""
from pathlib import Path
import json
import os
import sys
import time

BASE=Path(__file__).resolve().parent
os.environ['TORCH_HOME']=str(BASE/'cache/torch')
sys.path.insert(0,str(BASE/'AnomalyDINO'))
import torch
import numpy as np
from PIL import Image
from src.backbones import get_model
from src.utils import augment_image,limit_cpu_threads,list_images
from baseline import CATEGORIES

if __name__=='__main__':
    # Avoid sharing the GPU with the measured baseline reproduction.
    for _ in range(240):
        if all((BASE.parent/'outputs/anomalydino'/f'{cat}_1shot_seed2'/'metrics.json').exists() for cat in CATEGORIES): break
        time.sleep(15)
    else: raise TimeoutError('DINO stage matrix is not complete')
    limit_cpu_threads(4)
    model=get_model('dinov2_vits14','cuda',smaller_edge_size=448)
    root=BASE/'data/VisA_pytorch/1cls'; dest=BASE/'feature_cache'; dest.mkdir(exist_ok=True)
    manifest={'model':'dinov2_vits14','shorter_edge':448,'crop':'bottom/right to multiple of 14',
              'source_hashes':json.loads((BASE/'source_hashes.json').read_text()),'entries':[]}
    count=0
    for cat in CATEGORIES:
        files=[root/cat/'train/good'/n for n in list_images(root/cat/'train/good')]
        jobs=[('calibration',p,False) for p in files[:20]]
        jobs += [('reference_pool',p,True) for p in files[20:44]]
        jobs += [('test_'+kind,root/cat/'test'/kind/name,False) for kind in ['good','bad'] for name in list_images(root/cat/'test'/kind)]
        for group,path,rotate in jobs:
            image=np.asarray(Image.open(path).convert('RGB'))
            variants=augment_image(image) if rotate else [image]
            for i,variant in enumerate(variants):
                folder=dest/cat/group; folder.mkdir(parents=True,exist_ok=True)
                file=folder/f'{path.stem}_angle{i*45}.npy'
                tensor,grid=model.prepare_image(variant)
                if not file.exists(): np.save(file,model.extract_features(tensor))
                manifest['entries'].append({'category':cat,'group':group,'source':str(path.relative_to(root)),
                    'angle':i*45,'grid':grid,'file':str(file.relative_to(dest))})
                count+=1
        (dest/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print(f'Cached {cat}: cumulative {count} arrays',flush=True)
    print('FROZEN FEATURE CACHE COMPLETE',flush=True)
