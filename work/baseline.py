"""Normal-only template difference. Raw maps are retained for pooled pixel AUROC."""
import argparse
import csv
import json
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
from exact_metrics import pixel_auroc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CATEGORIES = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum']

def save_maps(path,amap,mask,compress=False):
    if not compress:
        np.savez(path,anomaly_map=amap,mask=mask)
        return
    # Lossless level-1 ZIP retains ordinary np.load compatibility and avoids
    # spending most of the experiment time compressing already-computed maps.
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for name,array in [('anomaly_map',amap),('mask',mask)]:
            with archive.open(name+'.npy','w') as stream:
                np.save(stream,array,allow_pickle=False)


def load(path, size=448, mask=False):
    im = (path if isinstance(path,Image.Image) else Image.open(path)).convert('L' if mask else 'RGB')
    w, h = im.size
    nw, nh = (int(size*w/h), size) if w > h else (size, int(size*h/w))
    im = im.resize((nw, nh), Image.Resampling.NEAREST if mask else Image.Resampling.BICUBIC)
    im = im.crop((0, 0, nw-nw % 14, nh-nh % 14))
    a = np.asarray(im)
    return a > 0 if mask else a.astype(np.float32)/255


def selections(root, category, shot, seed):
    files = sorted((root/category/'train/good').glob('*.JPG'))
    if not files:
        files = sorted(p for p in (root/category/'train/good').iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'})
    if len(files) < 20+shot:
        raise ValueError(f'{category}: insufficient normal training files')
    calibration, pool = files[:20], files[20:]
    # Match the official implementation's deterministic per-seed slice after exclusion.
    refs = pool[seed*shot:(seed+1)*shot]
    if len(refs) != shot:
        raise ValueError('Insufficient reference images for this seed')
    assert not set(calibration) & set(refs)
    return calibration, refs


def predict(x, templates):
    maps = [np.abs(x-t).mean(axis=2) for t in templates]
    chosen = min(maps, key=lambda m: float(m.mean()))
    amap = gaussian_filter(chosen, sigma=4)
    return float(amap.max()), amap


def run(args):
    import cv2
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for cat in args.categories:
        calibration, refs = selections(root, cat, args.shot, args.seed)
        dest = out/f'{cat}_{args.shot}shot_seed{args.seed}'
        dest.mkdir(exist_ok=True)
        manifest = {'references':[p.name for p in refs], 'calibration':[p.name for p in calibration],
                    'shot':args.shot,'seed':args.seed,'resolution':448,
                    'selection':'official deterministic slice after first-20 exclusion'}
        (dest/'references.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        templates=[]
        for p in refs:
            x=np.asarray(Image.open(p).convert('RGB'))
            for angle in range(0,360,45):
                h,w=x.shape[:2]
                transform=cv2.getRotationMatrix2D((w/2,h/2), angle,1)
                aug=cv2.warpAffine(x,transform,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT)
                templates.append(load(Image.fromarray(aug)))
        threshold=float(np.percentile([predict(load(p),templates)[0] for p in calibration],95))
        paths=sorted(p for p in (root/cat/'test').glob('*/*') if p.suffix.lower() in {'.jpg','.jpeg','.png'})
        labels=[]; scores=[]; masks=[]; maps=[]; rows=[]; times=[]
        shown={'good':0,'bad':0}
        for p in paths:
            start=time.perf_counter()
            x=load(p); score, amap=predict(x,templates)
            elapsed=time.perf_counter()-start
            bad=p.parent.name!='good'
            if bad:
                mp=root/cat/'ground_truth'/p.parent.name/(p.stem+'.png')
                if not mp.exists(): mp=mp.with_name(p.stem+'_mask.png')
                mask=load(mp,mask=True)
            else: mask=np.zeros(amap.shape,dtype=bool)
            assert mask.shape==amap.shape
            labels.append(int(bad)); scores.append(score); masks.append(mask.ravel()); maps.append(amap.ravel()); times.append(elapsed)
            rows.append([str(p),int(bad),score,threshold,'NG' if score>threshold else 'OK',elapsed])
            save_maps(dest/f'{p.parent.name}_{p.stem}.npz',amap,mask,args.compress)
            key='bad' if bad else 'good'
            if shown[key]<3:
                fig,axs=plt.subplots(1,3,figsize=(12,4))
                axs[0].imshow(x); axs[0].set_title(f'{key}: {p.name}')
                axs[1].imshow(mask,cmap='gray',vmin=0,vmax=1); axs[1].set_title('Ground truth')
                axs[2].imshow(x); hm=axs[2].imshow(amap,cmap='turbo',alpha=.55,vmin=0,vmax=1)
                axs[2].set_title(f'Score {score:.4f}; threshold {threshold:.4f}')
                for ax in axs: ax.axis('off')
                fig.colorbar(hm,ax=axs[2],fraction=.046); fig.tight_layout()
                fig.savefig(dest/f'example_{key}_{p.stem}.png',dpi=160); plt.close(fig)
                shown[key]+=1
        metrics={'category':cat,'shot':args.shot,'seed':args.seed,'n_test':len(paths),
                 'image_auroc':roc_auc_score(labels,scores),
                 'pixel_auroc':pixel_auroc(masks,maps),
                 'threshold':threshold,'inference_seconds_mean':float(np.mean(times)),
                 'timing_includes':'image loading, geometric preprocessing, template difference, smoothing; excludes saving/metrics',
                 'device':'CPU','peak_gpu_memory_bytes':0,'resolution':'shorter edge 448, crop bottom/right to multiple of 14',
                 'postprocessing':'eight reference rotations; closest by mean absolute RGB difference; Gaussian sigma=4; max image score'}
        (dest/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
        with (dest/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f); writer.writerow(['path','label','score','threshold','decision','seconds']); writer.writerows(rows)
        print(json.dumps(metrics),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True); p.add_argument('--out',default='outputs/baseline')
    p.add_argument('--categories',nargs='+',default=['cashew'],choices=CATEGORIES)
    p.add_argument('--shot',type=int,default=1,choices=[1,2,4,8]); p.add_argument('--seed',type=int,default=0,choices=[0,1,2])
    p.add_argument('--compress',action='store_true',help='Lossless compression for stored maps; no scoring change')
    run(p.parse_args())
