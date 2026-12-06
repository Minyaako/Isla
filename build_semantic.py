"""Build offline semantic indexes for both web (80) and default (75) overlap."""
from pathlib import Path
from contextlib import nullcontext
import os
import numpy as np
from sidehub import Run
from memosearch.corpus import make_chunks
from memosearch.semantic import encode, index_path

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('text', nargs='?', default='data/hongloumeng.txt')
    args = parser.parse_args()
    text = Path(args.text).read_text(encoding='utf-8')
    configured = bool(os.environ.get('SIDEHUB_CONFIG') or os.environ.get('SIDEHUB_URL') or
                      (Path.home()/'.side-screen-hub/experiments/experiment-connection.json').exists())
    monitor = Run('MemoSearch BGE 索引构建', project='MemoSearch', source='local-memosearch', kind='local') if configured else nullcontext(None)
    if not configured:
        print('SideHub未配置，保留本地实际批次进度。', flush=True)
    with monitor as run:
        for overlap in (80, 75):
            chunks = make_chunks(text, overlap=overlap)
            path = index_path(chunks)
            if path.exists():
                print(f'cached overlap={overlap}', flush=True)
                continue
            def progress(current, total):
                if run:
                    run.update(current, total, unit='chunks', stage=f'encode-overlap-{overlap}')
                print(f'{overlap}: {current}/{total}', flush=True)
            vectors = encode([c.chapter_title + '。' + c.text for c in chunks], progress)
            path.parent.mkdir(exist_ok=True)
            temporary = path.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                np.save(stream, vectors, allow_pickle=False)
            os.replace(temporary, path)
            print(f'saved {path.name}', flush=True)
