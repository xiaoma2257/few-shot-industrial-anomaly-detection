"""Post-evaluation descriptive failure categories; never changes model settings."""
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label

BASE=Path(__file__).resolve().parent; OUT=BASE.parent/'outputs'
ROOT=BASE/'data/VisA_pytorch/1cls'; DEST=OUT/'final_audit'; DEST.mkdir(exist_ok=True)
CATS=['candle','capsules','cashew','chewinggum','fryum','pipe_fryum']
SOURCES={'template':OUT/'baseline','official':OUT/'optimization/official','fusion':OUT/'optimization/fusion'}
annotations={}
for cat in CATS:
    for kind in ['bad','good']:
        for p in sorted((ROOT/cat/'test'/kind).glob('*.JPG')):
            if kind=='bad':
                mask=np.asarray(Image.open(ROOT/cat/'ground_truth/bad'/f'{p.stem}.png'))>0
                area=float(mask.mean()); components=int(label(mask)[1]); pixels=int(mask.sum())
            else:
                area=0.;components=0;pixels=0
            size='normal' if kind=='good' else 'area_le_0.1pct' if area<=.001 else 'area_0.1_to_1pct' if area<=.01 else 'area_gt_1pct'
            annotations[cat,kind,p.stem]={'category':cat,'kind':kind,'filename':p.name,'defect_area_fraction':area,'defect_pixels':pixels,'components':components,'size_group':size}
records=[]
for method,source in SOURCES.items():
    for cat in CATS:
      for shot in [1,2,4,8]:
       for seed in range(3):
        folder=source/f'{cat}_{shot}shot_seed{seed}'
        rows=list(csv.DictReader((folder/'predictions.csv').open(encoding='utf-8')))
        for row in rows:
            p=Path(row['path']); meta=annotations[cat,p.parent.name,p.stem]
            assert int(row['label'])==int(p.parent.name=='bad')
            records.append({**meta,'method':method,'shot':shot,'seed':seed,'score':float(row['score']),
                'threshold':float(row['threshold']),'decision':row['decision'],'error':int((row['decision']=='NG')!=(row['label']=='1'))})
fields=list(records[0])
with (DEST/'failure_records.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
summary=[]
for method in SOURCES:
 for shot in [1,2,4,8]:
  for group in ['normal','area_le_0.1pct','area_0.1_to_1pct','area_gt_1pct']:
    seed_rates=[];category_rates=[]
    for seed in range(3):
        rates=[]
        for cat in CATS:
            subset=[r for r in records if r['method']==method and r['shot']==shot and r['seed']==seed and r['category']==cat and r['size_group']==group]
            if subset:
                rate=float(np.mean([r['error'] for r in subset])); rates.append(rate)
                category_rates.append({'category':cat,'seed':seed,'n':len(subset),'error_rate':rate})
        if rates:seed_rates.append(float(np.mean(rates)))
    summary.append({'method':method,'shot':shot,'group':group,'metric':'false_positive_rate' if group=='normal' else 'false_negative_rate',
        'macro_mean':float(np.mean(seed_rates)) if seed_rates else None,'sample_std_over_seeds':float(np.std(seed_rates,ddof=1)) if len(seed_rates)>1 else None,
        'per_category_seed':category_rates})
result={'scope':'post-evaluation descriptive diagnostic, not model or parameter selection',
    'area_definition':'positive original-resolution mask pixels divided by original mask size; groups fixed at 0.1% and 1%; normal images separate',
    'aggregation':'mean over represented categories within seed, then mean/std over seeds; categories with zero examples in a bin omitted and listed in support',
    'distinct_test_images':len(annotations),'distinct_anomalous_images':sum(m['kind']=='bad' for m in annotations.values()),
    'distinct_anomalous_images_by_group':{g:sum(m['size_group']==g for m in annotations.values()) for g in ['area_le_0.1pct','area_0.1_to_1pct','area_gt_1pct']},
    'prediction_records':len(records),'caveat':'repeated measurements of same test images; area is not a defect-type label, and these bins do not establish causality',
    'summary':summary}
(DEST/'failure_diagnostics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
assert len(annotations)==960 and len(records)==34560
print(json.dumps({k:result[k] for k in ['distinct_test_images','distinct_anomalous_images_by_group','prediction_records']}),flush=True)
