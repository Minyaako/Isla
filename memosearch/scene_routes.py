"""Retrieve short narrative scenes and adjacent context in the same chapter."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from . import qwen_embedding as emb


def temporal(order, chapters):
    used = set()
    order = iter(map(int, order))
    while True:
        seeds = []
        for k in order:
            if k not in used:
                used.add(k)
                seeds.append(k)
                yield k
                if len(seeds) == 7:
                    break
        if not seeds:
            return
        neighbors = 0
        for k in seeds:
            for n in (k + 1, k - 1):
                if 0 <= n < len(chapters) and chapters[n] == chapters[k] and n not in used:
                    used.add(n)
                    yield n
                    neighbors += 1
                    if neighbors == 3:
                        break
            if neighbors == 3:
                break


class SceneRoutes:
    def __init__(self, book, corpus_hash, engine):
        base = Path(__file__).resolve().parents[1] / 'data' / 'scene_index'
        meta = json.loads((base / f'{book}.json').read_bytes())
        if meta['corpus_sha256'] != corpus_hash or meta['revision'] != emb.REVISION:
            raise ValueError('情景索引与原文或编码模型版本不一致')
        self.ids = [c.id for c in engine.chunks]
        self.standard = engine.embedding_vectors
        self.chapters, self.passages = zip(*meta['scenes'])
        self.scenes = np.load(base / f'{book}.npy', mmap_mode='r', allow_pickle=False)
        if self.scenes.shape != (len(self.passages), self.standard.shape[1]) or set(self.passages) - set(self.ids):
            raise ValueError('情景向量与原文映射不一致')

    def search(self, text, vector, graph, event):
        dense = [self.ids[i] for i in np.argsort(-(self.standard @ vector), kind='stable')[:40]]
        extra = {}
        order = np.argsort(-(self.scenes @ vector), kind='stable')
        for i in temporal(order, self.chapters):
            extra[self.passages[i]] = None
            if len(extra) == 40:
                break
        ranks = defaultdict(float)
        for route in (dense, extra):
            for rank, passage in enumerate(route, 1):
                ranks[passage] += 1 / (20 + rank)
        return dict(candidate=sorted(ranks, key=ranks.get, reverse=True)[:40], top=dense[:2],
                    seeds=['c:' + c for c in list(extra)[:5]], origins=[], paths={})
