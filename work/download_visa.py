import concurrent.futures
import shutil
import time
import urllib.request
from pathlib import Path

URL='https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar'
SIZE=1929840640
CHUNK=32*1024*1024
ROOT=Path(__file__).resolve().parent/'downloads'
PARTS=ROOT/'parts'; PARTS.mkdir(exist_ok=True)

def fetch(i):
    start=i*CHUNK; end=min(SIZE,start+CHUNK)-1
    p=PARTS/f'{i:03d}.part'
    for attempt in range(8):
        n=p.stat().st_size if p.exists() else 0
        if n==end-start+1: return i
        try:
            request=urllib.request.Request(URL,headers={'Range':f'bytes={start+n}-{end}'})
            with urllib.request.urlopen(request,timeout=60) as r:
                assert r.status==206, f'Unexpected response {r.status}'
                assert r.headers['Content-Range'].startswith(f'bytes {start+n}-')
                with p.open('ab') as f:
                    while data:=r.read(1024*1024): f.write(data)
        except Exception as e:
            print(f'part {i} retry {attempt}: {e}',flush=True); time.sleep(2)
    if p.stat().st_size!=end-start+1: raise RuntimeError(f'Incomplete part {i}')
    return i

if __name__=='__main__':
    existing=ROOT/'VisA_20220922.tar'
    if existing.exists() and existing.stat().st_size==SIZE:
        print('Complete archive already exists'); raise SystemExit(0)
    count=(SIZE+CHUNK-1)//CHUNK
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for k,f in enumerate(concurrent.futures.as_completed([pool.submit(fetch,i) for i in range(count)])):
            print(f'Completed {k+1}/{count}, part {f.result()}',flush=True)
    temp=ROOT/'VisA_20220922.complete.tar'
    with temp.open('wb') as dest:
        for i in range(count):
            with (PARTS/f'{i:03d}.part').open('rb') as src: shutil.copyfileobj(src,dest)
    assert temp.stat().st_size==SIZE
    temp.replace(ROOT/'VisA_20220922.tar')
    print('ARCHIVE COMPLETE',flush=True)
