"""Resumable verified download from the pinned official model repository."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import time
import requests

ROOT = Path(__file__).resolve().parent
DEST = ROOT/'models/bge-reranker-v2-m3'
INFO = json.loads((ROOT/'data/reranker_provenance.json').read_text())
PROXY = {}

def get_file(item):
    name, size = item['name'], item['size']
    dest = DEST/name
    if dest.exists() and dest.stat().st_size == size:
        if not item['sha256'] or hashlib.sha256(dest.read_bytes()).hexdigest() == item['sha256']:
            return
    # Mirror bytes must match the pinned official size and SHA256 above.
    url = f"https://modelscope.cn/models/{INFO['model']}/resolve/master/{name}"
    parts = 16 if size > 100_000_000 else 1
    block = (size + parts-1)//parts
    def part(i):
        start, end = i*block, min(size,(i+1)*block)-1
        path = DEST/f'{name}.part{i}'
        expected = end-start+1
        for attempt in range(6):
            done = path.stat().st_size if path.exists() else 0
            if done == expected:
                return path
            if done > expected:
                raise ValueError('Oversized partial download')
            try:
                with requests.get(url, headers={'Range':f'bytes={start+done}-{end}'},
                                  proxies=PROXY, stream=True, timeout=(20,60)) as response:
                    response.raise_for_status()
                    full_response = response.status_code == 200 and start+done == 0 and end == size-1
                    if not full_response and (response.status_code != 206 or not response.headers.get('Content-Range','').startswith(f'bytes {start+done}-{end}/')):
                        raise ValueError('Server did not honor exact byte range')
                    with path.open('ab') as out:
                        for chunk in response.iter_content(1024*1024):
                            out.write(chunk)
                if path.stat().st_size == expected:
                    print(f'{name}: part {i+1}/{parts}',flush=True)
                    return path
            except requests.RequestException:
                if attempt == 5:
                    raise
                time.sleep(2)
        raise RuntimeError('Incomplete download')
    with ThreadPoolExecutor(max_workers=16) as pool:
        files = list(pool.map(part, range(parts)))
    tmp = dest.with_suffix(dest.suffix+'.assembling')
    digest = hashlib.sha256()
    with tmp.open('wb') as out:
        for path in files:
            with path.open('rb') as stream:
                while chunk := stream.read(1024*1024):
                    digest.update(chunk);out.write(chunk)
    if tmp.stat().st_size != size or (item['sha256'] and digest.hexdigest() != item['sha256']):
        raise ValueError('Download integrity check failed')
    tmp.replace(dest)
    for path in files:
        path.unlink()
    print(f'verified {name}',flush=True)

if __name__ == '__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    for item in INFO['files']:
        if item['name'] in {'config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','model.safetensors'}:
            get_file(item)
    (DEST/'REVISION').write_text(INFO['revision'])
