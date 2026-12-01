"""Course harness calling the official detector; shared resized-mask evaluation.
Uses raw official patch distances and image score, with no detector algorithm change.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
import shutil

BASE=Path(__file__).resolve().parent
os.environ.setdefault('TORCH_HOME',str(BASE/'cache/torch'))
sys.path.insert(0,str(BASE/'AnomalyDINO'))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from src.backbones import get_model
from src.detection import run_anomaly_detection
from src.utils import dists2map, limit_cpu_threads
from baseline import load, selections, CATEGORIES
from exact_metrics import pixel_auroc


def evaluate(root, dest, category, scores, threshold, seed):
    rows=[]; masks=[]; maps=[]
    for rel,score in scores.items():
        image=root/category/'test'/rel
        bad=image.parent.name!='good'
        x=load(image)
        patch=np.load(dest/f'anomaly_maps/seed={seed}'/category/'test'/image.parent.name/(image.stem+'.npy'))
        amap=dists2map(patch,x.shape).astype(np.float32)
        if bad:
            mask=load(root/category/'ground_truth'/image.parent.name/(image.stem+'.png'),mask=True)
        else: mask=np.zeros(amap.shape,dtype=bool)
        assert mask.shape==amap.shape
        masks.append(mask.ravel()); maps.append(amap.ravel())
        rows.append({'path':rel,'label':int(bad),'score':float(score),'threshold':threshold,'decision':'NG' if score>threshold else 'OK'})
    image_auc=roc_auc_score([r['label'] for r in rows],[r['score'] for r in rows])
    pixel_auc=pixel_auroc(masks,maps)
    with (dest/'predictions.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    # Representative examples plus actual strongest false positives / false negatives.
    chosen=[r for r in rows if r['label']==0][:2]+[r for r in rows if r['label']==1][:3]
    chosen+=sorted([r for r in rows if r['label']==0 and r['decision']=='NG'],key=lambda r:-r['score'])[:2]
    chosen+=sorted([r for r in rows if r['label']==1 and r['decision']=='OK'],key=lambda r:r['score'])[:2]
    for i,r in enumerate(chosen):
        image=root/category/'test'/r['path']; x=load(image)
        patch=np.load(dest/f'anomaly_maps/seed={seed}'/category/'test'/image.parent.name/(image.stem+'.npy'))
        amap=dists2map(patch,x.shape)
        mask=load(root/category/'ground_truth'/image.parent.name/(image.stem+'.png'),mask=True) if r['label'] else np.zeros(amap.shape)
        fig,axs=plt.subplots(1,3,figsize=(12,4))
        axs[0].imshow(x); axs[0].set_title(r['path']); axs[1].imshow(mask,cmap='gray'); axs[1].set_title('Ground truth')
        axs[2].imshow(x); hm=axs[2].imshow(amap,alpha=.55,cmap='turbo',vmin=0,vmax=1)
        axs[2].set_title(f"{r['decision']} | score {r['score']:.4f} | threshold {threshold:.4f}")
        for ax in axs: ax.axis('off')
        fig.colorbar(hm,ax=axs[2],fraction=.046); fig.tight_layout(); fig.savefig(dest/f'example_{i}_{image.parent.name}_{image.stem}.png',dpi=160); plt.close(fig)
    return {'image_auroc':float(image_auc),'pixel_auroc':float(pixel_auc),'n_test':len(rows),
            'normal_test_false_positive_rate':float(np.mean([r['decision']=='NG' for r in rows if not r['label']])),
            'anomaly_test_false_negative_rate':float(np.mean([r['decision']=='OK' for r in rows if r['label']])),
            'pixel_evaluation':'ALL test images; masks nearest-neighbor resized shorter edge 448 and bottom/right cropped to multiple of 14; raw maps bilinear resized and Gaussian sigma4; no per-image score normalization'}


def main(a):
    root=Path(a.root).resolve(); out=Path(a.out).resolve(); out.mkdir(parents=True,exist_ok=True)
    limit_cpu_threads(4)
    model=get_model('dinov2_vits14','cuda',smaller_edge_size=448)
    for category in a.categories:
        dest=out/f'{category}_{a.shot}shot_seed{a.seed}'; dest.mkdir(parents=True,exist_ok=True)
        if (dest/'metrics.json').exists(): continue
        np.random.seed(a.seed); torch.manual_seed(a.seed)
        calibration,refs=selections(root,category,a.shot,a.seed)
        for _ in range(5):
            tensor,_=model.prepare_image(str(refs[0])); model.extract_features(tensor)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        scores,bank_time,times=run_anomaly_detection(model,category,str(root),a.shot,{category:['bad']},str(dest),
            save_examples=False,masking=True,rotation=True,faiss_on_cpu=True,seed=a.seed,save_patch_dists=True,save_tiffs=False)
        peak=torch.cuda.max_memory_allocated()
        # Calibration-only view: never part of the test-set evaluation or reference memory.
        calroot=BASE/'calibration_view'; train=calroot/category/'train/good'; test=calroot/category/'test/calibration'
        train.mkdir(parents=True,exist_ok=True); test.mkdir(parents=True,exist_ok=True)
        for p in (root/category/'train/good').iterdir():
            link=train/p.name
            if not link.exists(): shutil.copyfile(p,link)
        for p in calibration:
            link=test/p.name
            if not link.exists(): shutil.copyfile(p,link)
        np.random.seed(a.seed); torch.manual_seed(a.seed)
        cal_scores,_,_=run_anomaly_detection(model,category,str(calroot),a.shot,{category:['calibration']},str(dest/'calibration'),
            save_examples=False,masking=True,rotation=True,faiss_on_cpu=True,seed=a.seed,save_patch_dists=False,save_tiffs=False)
        threshold=float(np.percentile(list(cal_scores.values()),95))
        metrics=evaluate(root,dest,category,scores,threshold,a.seed)
        metrics.update(category=category,shot=a.shot,seed=a.seed,threshold=threshold,
            inference_seconds_mean=float(np.mean(list(times.values()))),memory_bank_seconds=bank_time,
            peak_gpu_allocated_bytes=peak,device=torch.cuda.get_device_name(0),
            model='dinov2_vits14',resolution=448,preprocess='agnostic',faiss='CPU',
            timing_includes='image loading, frozen feature extraction, PCA mask, nearest-neighbor scoring; excludes saving, full-size map interpolation, and evaluation',
            calibration_scores=cal_scores,references=[p.name for p in refs],calibration_files=[p.name for p in calibration])
        (dest/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
        print(json.dumps(metrics),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',default=str(BASE/'data/VisA_pytorch/1cls'))
    p.add_argument('--out',default='outputs/anomalydino'); p.add_argument('--categories',nargs='+',default=['cashew'],choices=CATEGORIES)
    p.add_argument('--shot',type=int,default=1,choices=[1,2,4,8]); p.add_argument('--seed',type=int,default=0,choices=[0,1,2])
    main(p.parse_args())
