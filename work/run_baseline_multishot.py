from pathlib import Path
import shutil
import subprocess
import sys

BASE=Path(__file__).resolve().parent
CATS=['candle','capsules','cashew','chewinggum','fryum','pipe_fryum']
if __name__=='__main__':
    for shot in [2,4,8]:
        for seed in range(3):
            for cat in CATS:
                target=BASE.parent/'outputs/baseline'/f'{cat}_{shot}shot_seed{seed}'/'metrics.json'
                if target.exists(): continue
                if shutil.disk_usage(BASE).free<1024**3: raise RuntimeError('Less than 1GB disk space remaining; stop safely')
                print(f'START template {cat} {shot}-shot seed{seed}',flush=True)
                subprocess.run([sys.executable,'-u',str(BASE/'baseline.py'),'--root',str(BASE/'data/VisA_pytorch/1cls'),
                    '--categories',cat,'--shot',str(shot),'--seed',str(seed),'--compress'],check=True)
    print('FULL TEMPLATE MATRIX COMPLETE',flush=True)
