import argparse
from pathlib import Path
import subprocess
import sys

BASE=Path(__file__).resolve().parent
CATS=['candle','capsules','cashew','chewinggum','fryum','pipe_fryum']

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('method',choices=['baseline','anomalydino']); a=p.parse_args()
    for seed in [0,1,2]:
        for cat in CATS:
            target=BASE.parent/'outputs'/a.method/f'{cat}_1shot_seed{seed}'/'metrics.json'
            if target.exists(): continue
            script='baseline.py' if a.method=='baseline' else 'run_course_dino.py'
            cmd=[sys.executable,'-u',str(BASE/script),'--categories',cat,'--seed',str(seed)]
            if a.method=='baseline': cmd+=['--root',str(BASE/'data/VisA_pytorch/1cls')]
            print(f'START {a.method}: {cat}, seed{seed}',flush=True)
            subprocess.run(cmd,check=True)
    print('STAGE 1-SHOT / THREE-SEED MATRIX COMPLETE',flush=True)
