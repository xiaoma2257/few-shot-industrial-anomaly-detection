from pathlib import Path
import os
import sys
import json

BASE=Path(__file__).resolve().parent
os.environ['TORCH_HOME']=str(BASE/'cache/torch')
sys.path.insert(0,str(BASE/'AnomalyDINO'))
import torch
import numpy as np
from PIL import Image
from src.backbones import get_model
from src.utils import augment_image,limit_cpu_threads

if __name__=='__main__':
    limit_cpu_threads(4)
    model=get_model('dinov2_vits14','cuda',smaller_edge_size=448,layers=[8])
    metadata=json.loads((BASE/'feature_cache/manifest.json').read_text())
    dest=BASE/'feature_cache_block8'; dest.mkdir(exist_ok=True)
    # Group by original file: rotations follow exactly the original augmentation order.
    grouped={}
    for entry in metadata['entries']: grouped.setdefault(entry['source'],[]).append(entry)
    completed=0
    for source,entries in grouped.items():
        image=np.asarray(Image.open(BASE/'data/VisA_pytorch/1cls'/source).convert('RGB'))
        variants=augment_image(image) if entries[0]['group']=='reference_pool' else [image]
        for entry in entries:
            file=dest/entry['file']; file.parent.mkdir(parents=True,exist_ok=True)
            if not file.exists():
                tensor,grid=model.prepare_image(variants[entry['angle']//45])
                assert list(grid)==entry['grid']
                np.save(file,model.extract_features(tensor))
            completed+=1
        if completed%100<8: print(f'{completed}/{len(metadata["entries"])} early-block arrays',flush=True)
    metadata['block_zero_based']=8
    (dest/'manifest.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('EARLY FEATURE CACHE COMPLETE',flush=True)
