"""CPU-only template timing, using exactly the paired DINO benchmark image list."""
import json
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image
from baseline import load,predict,CATEGORIES,selections

BASE=Path(__file__).resolve().parent
if __name__=='__main__':
    cv2.setNumThreads(4)
    root=BASE/'data/VisA_pytorch/1cls'; records=[]
    dino=json.loads((BASE.parent/'outputs/optimization/uncached_benchmark.json').read_text())
    for cat in CATEGORIES:
      for shot in [1,8]:
        paired=next(r for r in dino['records'] if r['category']==cat and r['shot']==shot and r['method']=='official')
        paths=[root/p for p in paired['paths']]
        _,refs=selections(root,cat,shot,0); templates=[]
        for p in refs:
            x=np.asarray(Image.open(p).convert('RGB')); h,w=x.shape[:2]
            for angle in range(0,360,45):
                matrix=cv2.getRotationMatrix2D((w/2,h/2),angle,1)
                aug=cv2.warpAffine(x,matrix,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT)
                templates.append(load(Image.fromarray(aug)))
        for _ in range(5):predict(load(paths[0]),templates)
        timings=[]
        for p in paths:
            start=time.perf_counter(); score,amap=predict(load(p),templates); timings.append(time.perf_counter()-start)
        records.append({'category':cat,'shot':shot,'method':'template','n_images':10,
            'mean_seconds':float(np.mean(timings)),'median_seconds':float(np.median(timings)),
            'per_image_seconds':timings,'peak_torch_gpu_allocated_bytes':0,
            'cpu_template_payload_bytes':sum(t.nbytes for t in templates),'paths':paired['paths']})
        print(f'Benchmarked template {cat} {shot}-shot',flush=True)
    result={'device':'CPU-only Python process on same laptop; no CUDA model loaded','resolution':448,
            'includes':'PIL loading, same geometric preprocessing, all RGB template differences, smoothing, image aggregation',
            'excludes':'template construction, saving and evaluation','records':records}
    (BASE.parent/'outputs/optimization/template_benchmark.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
