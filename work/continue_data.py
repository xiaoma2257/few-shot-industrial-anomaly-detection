"""Wait for the active official download, prepare official split, run first baseline.
Stops on timeout, truncated archive, preparation failure, or baseline failure.
"""
import os
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

base=Path(__file__).resolve().parent
os.chdir(base.parent)
url='https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar'
archive=base/'downloads/VisA_20220922.tar'
with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=60) as response:
    expected=int(response.headers['Content-Length'])
print(f'Expected archive bytes: {expected}',flush=True)
for _ in range(1440):
    size=archive.stat().st_size if archive.exists() else 0
    if size==expected: break
    if size>expected: raise RuntimeError('Archive larger than expected')
    print(f'Download {size}/{expected} bytes',flush=True)
    time.sleep(30)
else: raise TimeoutError('Download did not finish within 12 hours')
expected_hash = json.loads((base/'source_hashes.json').read_text())['downloads/VisA_20220922.tar']
with archive.open('rb') as stream:
    actual_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
if actual_hash != expected_hash:
    raise RuntimeError('VisA archive SHA-256 mismatch. Obtain a clean copy before extracting.')
data=base/'data'; data.mkdir(exist_ok=True)
subprocess.run(['tar','-xf',str(archive),'-C',str(data)],check=True)
raw=data/'VisA'
if not raw.exists(): raw=data
subprocess.run([sys.executable,str(base/'spot-diff/utils/prepare_data.py'),'--split-type','1cls','--data-folder',str(raw),'--save-folder',str(data/'VisA_pytorch'),'--split-file',str(base/'spot-diff/split_csv/1cls.csv')],check=True)
subprocess.run([sys.executable,str(base/'baseline.py'),'--root',str(data/'VisA_pytorch/1cls'),'--categories','cashew','--shot','1','--seed','0'],check=True)
print('FIRST REAL BASELINE COMPLETE. See outputs/baseline.',flush=True)
