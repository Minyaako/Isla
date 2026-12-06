"""Reader-scoped, reversible evidence feedback over the frozen six-passage search."""
from collections import Counter
from contextlib import closing
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import threading
from time import perf_counter
from uuid import UUID, uuid4

import numpy as np

from . import qwen_embedding as emb, reranker
from .corpus import make_chunks
from .detail_rank import detail_facets
from .episode_routes import EpisodeRoutes
from .extraction import read_annotations
from .frozen_selection import pick, retrieve
from .identity_retrieval import identity_hits
from .query_subgraph import query_subgraph
from .scene_routes import SceneRoutes
from .reader_association import FOLLOWUP, recall as recall_association
from .event_slot import apply_slot, source_for_question
from .retrieval import MemoSearch


DATA = Path(__file__).resolve().parents[1] / 'data'
BOOKS = {'sanguo': 'sanguo.txt', 'hongloumeng': 'hongloumeng.txt'}
MIN_SIMILARITY = 0.65
MAX_NEW_TARGETS = 4
# A request's stream must never enter the shared baseline cache's key or value.
_live_progress = ContextVar('reader_search_progress', default=None)


def _text(body, key, limit):
    value = body.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f'无效字段 {key}')
    return value.strip()


def _uuid(body, key):
    try:
        return str(UUID(_text(body, key, 36)))
    except ValueError:
        raise ValueError(f'无效标识 {key}') from None


@lru_cache(maxsize=2)
def _book(name):
    raw = (DATA / BOOKS[name]).read_text('utf8')
    chunks = make_chunks(raw, overlap=80)
    return raw, hashlib.sha256(raw.encode()).hexdigest(), {c.id: c for c in chunks}


@lru_cache(maxsize=1)
def _runtime(name):
    raw, _, _ = _book(name)
    annotations = read_annotations(raw)
    if annotations is None:
        raise ValueError('这本书尚未完成事件编码')
    engine = MemoSearch(raw, overlap=80, annotations=annotations)
    if not emb.attach(engine):
        raise ValueError('这本书尚未完成向量编码')
    return engine, EpisodeRoutes(engine, 120), {c.id: i for i, c in enumerate(engine.chunks)}


@lru_cache(maxsize=1)
def _scenes(name):
    return SceneRoutes(name, _book(name)[1], _runtime(name)[0])


@lru_cache(maxsize=24)
def _baseline(name, question, scene=False):
    engine, routes, index = _runtime(name)
    facets = detail_facets(question)
    traces = []
    progress = _live_progress.get()
    live_options = {}
    if progress is not None and not scene:
        def emit_seeds(stage, note, ids):
            record = dict(seeds=ids, origins=[], paths={})
            graph = query_subgraph(routes, [(question, record)], [], [], show_seeds=True)
            progress(stage, note, graph)

        people = routes.query_entity_seeds(question)
        emit_seeds('entities', '已定位提问中的人物，正在计算段落相似度。' if people else
                   '正在从原文中寻找与提问相近的段落。', people)
        def on_seeds(ids):
            emit_seeds('seeds', '原文起点已找到，正在沿记忆图扩散。', ids)
        live_options = dict(on_seeds=on_seeds, entity_seeds=people)

    def observe(text, vector, result):
        traces.append((text, vector, result))
        if progress is not None and len(traces) == 1:
            graph = query_subgraph(routes, [(text, result)], result['candidate'], [], show_seeds=True)
            note = '已定位短情景及同回相邻原文，正在汇集候选。' if scene else '已沿人物与事件扩展，正在汇集原文候选。'
            progress('routes', note, graph)

    backend = _scenes(name) if scene else routes
    pool, anchors, _ = retrieve(question, facets, backend, engine, index, observe=observe, **live_options)
    if scene and not set(anchors).issubset(pool):
        pool = list(dict.fromkeys(anchors + pool))[:40]
    introductions = {} if scene else identity_hits(engine, question)
    if introductions:
        # Identity evidence takes precedence in both anchor slots when available.
        anchors = list(dict.fromkeys([*introductions, *anchors]))[:2]
        pool = list(dict.fromkeys([*anchors, *introductions, *pool]))[:len(pool)]
    # Rare single-question pools omit a dense anchor after route fusion.
    for anchor in anchors:
        if anchor not in pool:
            pos = next(i for i in reversed(range(len(pool))) if pool[i] not in anchors)
            pool[pos] = anchor
    queries = tuple(facets) if len(facets) > 1 else (question,)
    texts = tuple(engine.by_id[c].text for c in pool)
    if progress is not None:
        graph = query_subgraph(routes, [(t, r) for t, _, r in traces], pool, [], show_seeds=True)
        progress('ranking', f'正在逐段评估 {len(pool)} 段候选原文。', graph)
    logits = np.array([reranker.score(q, texts) for q in queries])
    compact = [(text, dict(seeds=result['seeds'], origins=result['origins'],
                           paths={c: result['paths'][c] for c in pool if c in result['paths']}))
               for text, _, result in traces]
    return pool, anchors, pick(pool, anchors, logits), queries, logits, traces[0][1], compact


def _search_baseline(name, question, progress, *, scene=False):
    args = (name, question, True) if scene else (name, question)
    if progress is None:
        return _baseline(*args)
    computed = False

    def notify(stage, note, graph):
        nonlocal computed
        computed = True
        progress(stage, note, graph)

    token = _live_progress.set(notify)
    try:
        baseline = _baseline(*args)
    finally:
        _live_progress.reset(token)
    if not computed:
        progress('cached', '已复用同题的原文候选，正在核对本次读者反馈。')
    return baseline


def _chunk(c):
    return dict(id=c.id, chapter=c.chapter, title=c.chapter_title, start=c.start, end=c.end, text=c.text)


class ReaderMemory:
    _feedback_schema = """CREATE TABLE IF NOT EXISTS reader_feedback (
        id TEXT PRIMARY KEY, search_id TEXT NOT NULL REFERENCES reader_search(id),
        kind TEXT NOT NULL, source TEXT NOT NULL, target TEXT NOT NULL,
        active INTEGER NOT NULL DEFAULT 1)"""

    def __init__(self, db_path=None):
        self.db_path = Path(db_path or os.environ.get('MEMOSEARCH_READER_DB') or DATA / 'reader_feedback.sqlite3')
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        with closing(self.connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            db.execute("""CREATE TABLE IF NOT EXISTS reader_search (
                    id TEXT PRIMARY KEY, reader TEXT NOT NULL, corpus TEXT NOT NULL,
                    query TEXT NOT NULL, vector BLOB NOT NULL, shown TEXT NOT NULL
                )""")
            db.execute(self._feedback_schema)
            # Older databases constrained one row per kind. A revision needs its
            # own id so undo can recover the previous effective opinion.
            if any(idx['origin'] == 'u' for idx in db.execute('PRAGMA index_list(reader_feedback)')):
                db.execute('ALTER TABLE reader_feedback RENAME TO reader_feedback_legacy')
                db.execute(self._feedback_schema)
                db.execute("""INSERT INTO reader_feedback(rowid,id,search_id,kind,source,target,active)
                    SELECT rowid,id,search_id,kind,source,target,active FROM reader_feedback_legacy""")
                db.execute('DROP TABLE reader_feedback_legacy')
            db.execute('CREATE INDEX IF NOT EXISTS reader_search_scope ON reader_search(reader,corpus)')
            db.execute('CREATE INDEX IF NOT EXISTS reader_feedback_pair ON reader_feedback(search_id,source,target)')
            db.execute("""CREATE TABLE IF NOT EXISTS reader_feedback_request (
                search_id TEXT NOT NULL REFERENCES reader_search(id), request_id TEXT NOT NULL,
                feedback_id TEXT NOT NULL REFERENCES reader_feedback(id), PRIMARY KEY(search_id,request_id))""")

    def connect(self):
        db = sqlite3.connect(self.db_path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        return db

    def dispatch(self, action, body, *, progress=None):
        if not isinstance(body, dict):
            raise ValueError('需要一个请求对象')
        reader = _uuid(body, 'reader')
        name = _text(body, 'book', 20)
        if name not in BOOKS or action not in ('search', 'feedback', 'undo', 'lookup'):
            raise ValueError('未知书目或操作')
        _, corpus, chunks = _book(name)
        if action == 'lookup':
            chapter = body.get('chapter')
            keyword = body.get('keyword', '')
            if type(chapter) is not int or not 1 <= chapter <= 120 or not isinstance(keyword, str) or len(keyword) > 160:
                raise ValueError('回目或关键词无效')
            return dict(results=[_chunk(c) for c in chunks.values() if c.chapter == chapter and keyword.strip() in c.text])
        with self.lock, closing(self.connect()) as db, db:
            if action == 'search':
                return self.search(db, reader, name, corpus, chunks, body, progress=progress)
            db.execute('BEGIN IMMEDIATE')
            if action == 'feedback':
                return self.feedback(db, reader, corpus, chunks, body)
            fid = _uuid(body, 'feedbackId')
            row = db.execute("""SELECT f.kind,f.source,f.target,f.active,s.query,s.vector
                FROM reader_feedback f JOIN reader_search s ON s.id=f.search_id
                WHERE f.id=? AND s.reader=? AND s.corpus=?""", (fid, reader, corpus)).fetchone()
            if row is None:
                raise ValueError('未找到该读者在本书的反馈')
            context = (db, reader, corpus, row['source'], row['target'], row)
            before = self.preference(*context)
            db.execute('UPDATE reader_feedback SET active=0 WHERE id=?', (fid,))
            return self.receipt(fid, False, row['kind'], row['source'], row['target'],
                                row['query'], before, self.preference(*context))

    @staticmethod
    def cue_match(question, cue, observation):
        def normalized(text):
            text = ' '.join(text.split()).casefold()
            return text.rstrip('？?。.!！').rstrip() or text

        if normalized(question) == normalized(observation['query']):
            return 1.0, True
        old = np.frombuffer(observation['vector'], dtype=np.float32)
        similarity = float(cue @ old) if cue.shape == old.shape else 0.0
        return (min(1.0, similarity) if similarity >= MIN_SIMILARITY else 0.0), False

    @staticmethod
    def observations(db, reader, corpus, pair=()):
        """Each search has one current observation per pair. Undo reveals its predecessor."""
        sql = """SELECT f.rowid seq,f.kind,f.source,f.target,s.query,s.vector FROM reader_feedback f
            JOIN reader_search s ON s.id=f.search_id WHERE s.reader=? AND s.corpus=? AND f.active=1
            AND NOT EXISTS (SELECT 1 FROM reader_feedback newer WHERE newer.search_id=f.search_id
                AND newer.source=f.source AND newer.target=f.target AND newer.active=1 AND newer.rowid>f.rowid)"""
        if pair:
            sql += ' AND f.source=? AND f.target=?'
        return db.execute(sql + ' ORDER BY f.rowid', (reader, corpus, *pair))

    @staticmethod
    def preference(db, reader, corpus, src, dst, search):
        cue = np.frombuffer(search['vector'], dtype=np.float32)
        total, opinion = 0., None
        for obs in ReaderMemory.observations(db, reader, corpus, (src, dst)):
            weight, exact = ReaderMemory.cue_match(search['query'], cue, obs)
            total += -weight if obs['kind'] == 'reject' else weight
            if exact and obs['kind'] != 'link':
                opinion = obs['kind']
        return round(max(-3., min(3., total)), 3), opinion

    @staticmethod
    def receipt(fid, active, kind, src, dst, query, before, after):
        change = dict(kind=kind, source=src, target=dst, query=query,
                      beforeWeight=before[0], afterWeight=after[0])
        return dict(feedbackId=fid, active=active, source=src, target=dst, kind=kind,
                    query=query, change=change, decision=dict(before=before[1], after=after[1]))

    @staticmethod
    def feedback(db, reader, corpus, chunks, body):
        sid = _uuid(body, 'searchId')
        kind = body.get('kind')
        if kind not in ('link', 'passage', 'reject'):
            raise ValueError('反馈类型无效')
        src, dst = _text(body, 'source', 64), _text(body, 'target', 64)
        search = db.execute('SELECT shown,query,vector FROM reader_search WHERE id=? AND reader=? AND corpus=?',
                            (sid, reader, corpus)).fetchone()
        if search is None or src not in json.loads(search['shown']) or dst not in chunks:
            raise ValueError('反馈起点须来自该次检索的六段，终点须来自本书原文')
        if kind != 'link' and src != dst:
            raise ValueError('单段反馈的起点和终点须是同一段')
        if kind == 'link' and src == dst:
            raise ValueError('请选择另一段原文作为连接终点')
        context = (db, reader, corpus, src, dst, search)
        before = ReaderMemory.preference(*context)
        request_id = _uuid(body, 'requestId') if 'requestId' in body else None
        if request_id:
            saved = db.execute("""SELECT f.* FROM reader_feedback_request r
                JOIN reader_feedback f ON f.id=r.feedback_id WHERE r.search_id=? AND r.request_id=?""",
                               (sid, request_id)).fetchone()
            if saved:
                if (saved['kind'], saved['source'], saved['target']) != (kind, src, dst):
                    raise ValueError('该操作标识已经用于其他反馈')
                return ReaderMemory.receipt(saved['id'], bool(saved['active']), kind, src, dst,
                                            search['query'], before, before) | dict(replayed=True)
        sql = 'SELECT id,kind,active FROM reader_feedback WHERE search_id=? AND source=? AND target=?'
        if kind != 'link':
            sql += ' AND active=1'
        row = db.execute(sql + ' ORDER BY rowid DESC LIMIT 1', (sid, src, dst)).fetchone()
        if row and not row['active']:
            raise ValueError('这次检索的该条反馈已撤销，请重新检索后再确认')
        if row and row['kind'] == kind and (kind == 'link' or before[1] == kind):
            fid = row['id']
        else:
            fid = str(uuid4())
            db.execute('INSERT INTO reader_feedback (id,search_id,kind,source,target) VALUES (?,?,?,?,?)',
                       (fid, sid, kind, src, dst))
        if request_id:
            db.execute('INSERT INTO reader_feedback_request VALUES (?,?,?)', (sid, request_id, fid))
        return ReaderMemory.receipt(fid, True, kind, src, dst, search['query'],
                                    before, ReaderMemory.preference(*context))

    @staticmethod
    def activate(db, reader, corpus, mode, question, cue, pool, base):
        recent = set(pool[:20]) | set(base)
        links, preferences = Counter(), Counter()
        exact = {}
        for row in ReaderMemory.observations(db, reader, corpus):
            weight, same_question = ReaderMemory.cue_match(question, cue, row)
            if not weight:
                continue
            kind, source, target = row['kind'], row['source'], row['target']
            if kind == 'link':
                if mode == 'scene' or (mode == 'link' and source in recent) or (mode == 'passage' and target in pool):
                    links['link', source, target] += weight
            else:
                preferences[target] += -weight if kind == 'reject' else weight
                if same_question:
                    exact[target] = (row['seq'], kind)
        signals = {key: min(3., value) for key, value in links.items()}
        candidate_ids = set(pool) | {target for _, _, target in links}
        for target, net in preferences.items():
            if target in candidate_ids:
                kind = exact[target][1] if target in exact else ('reject' if net < 0 else 'passage')
                signals[kind, target, target] = max(-3., min(3., net))
        return signals, exact

    def search(self, db, reader, name, corpus, chunks, body, progress=None):
        started = perf_counter()
        question = _text(body, 'query', 500)
        mode = body.get('mode', 'link')
        if mode not in ('scene', 'link', 'frozen', 'passage', 'retain', 'event'):
            raise ValueError('查询模式无效')
        options = {'scene': True} if mode == 'scene' else {}
        base_pool, anchors, base, queries, scores, cue, traces = _search_baseline(name, question, progress, **options)
        pool, chosen = list(base_pool), list(base)
        links, impacts = [], []
        association = None
        event_slot = None
        engine, routes, _ = _runtime(name)
        if mode != 'frozen':
            signal_mode = 'passage' if mode in ('retain','event') else mode
            signals, exact = self.activate(db, reader, corpus, signal_mode, question, cue, pool, base)
            # Only an activated association can introduce a previously unseen target.
            strength, link_strength = Counter(), Counter()
            for (kind, src, dst), weight in signals.items():
                strength[dst] += weight
                if kind == 'link':
                    link_strength[dst] += weight
            additions = [c for c, _ in link_strength.most_common() if c not in pool][:MAX_NEW_TARGETS]
            protected = set(base) | set(strength) | {s for kind, s, _ in signals if kind == 'link'}
            replaceable = [i for i in reversed(range(len(pool))) if pool[i] not in protected]
            for pos, target in zip(replaceable, additions):
                pool[pos] = target
            if strength:
                scores = scores.copy()
                positions = [i for i, (old, new) in enumerate(zip(base_pool, pool)) if old != new]
                if positions:
                    extra = tuple(chunks[pool[i]].text for i in positions)
                    for j, query in enumerate(queries):
                        scores[j, positions] = reranker.score(query, extra)
                # Logit bias is capped, so explicit reader feedback competes with textual relevance.
                scores += [max(-4., min(4., 2.5 * strength[c])) for c in pool]
                blocked = {cid for cid, (_, kind) in exact.items() if kind == 'reject'}
                if blocked:
                    # Keep all candidates, but fill the six slots from unblocked
                    # passages first. A rejected anchor can also be replaced.
                    scores[:, [i for i, cid in enumerate(pool) if cid in blocked]] = -np.inf
                chosen = pick(pool, [c for c in anchors if c not in blocked], scores)
                promoted = sorted((c for c in exact if c in pool and exact[c][1] == 'passage'),
                                  key=lambda c: exact[c][0], reverse=True)
                chosen = list(dict.fromkeys(promoted + chosen))[:6]
            for (kind, src, dst), w in signals.items():
                weight = round(w, 3)
                mechanism = 'passage'
                if kind == 'link':
                    mechanism = 'traverse' if mode in ('link', 'scene') else 'targetScore'
                if mechanism == 'traverse' and dst in pool:
                    links.append(dict(source=src, target=dst, weight=weight))
                impacts.append(dict(kind=kind, source=src, target=dst, weight=weight,
                                    mechanism=mechanism,
                                    beforeCandidate=dst in base_pool, afterCandidate=dst in pool,
                                    beforeRank=base.index(dst) + 1 if dst in base else None,
                                    afterRank=chosen.index(dst) + 1 if dst in chosen else None,
                                    exactEndorsement=kind == 'passage' and dst in exact,
                                    exactRejection=kind == 'reject' and dst in exact,
                                    excerpt=chunks[dst].text[:180]))
            if mode in ('link','retain','event') and routes is not None:
                history = list(self.observations(db, reader, corpus))
                negative = {dst for (kind, _, dst) in signals if kind == 'reject'}
                negative.update(cid for cid, (_, kind) in exact.items() if kind == 'reject')
                positive = {dst for (_, _, dst), weight in signals.items() if weight > 0}
                positive.update(c for c in exact if exact[c][1]=='passage')
                match = source_for_question(question, history, negative)
                if mode == 'link' and any(row['kind'] == 'passage' for row in history):
                    previous = None
                    if FOLLOWUP.match(question):
                        prior = db.execute('SELECT query FROM reader_search WHERE reader=? AND corpus=? '
                                           'AND query!=? ORDER BY rowid DESC LIMIT 1',
                                           (reader, corpus, question)).fetchone()
                        previous = prior['query'] if prior else None
                    if match:
                        positive.add(match[0])
                    association = recall_association(history, previous, question, cue, self.cue_match,
                                                     engine, routes, pool, chosen, queries,
                                                     positive | set(anchors), negative)
                    if association:
                        target, tail = association['target'], association['replaced']
                        if target not in pool:
                            keep = set(chosen) | positive | {association['source']}
                            slot = next((i for i in reversed(range(len(pool))) if pool[i] not in keep), None)
                            if slot is None:
                                association = None
                            else:
                                pool[slot] = target
                        if association:
                            chosen[chosen.index(tail)] = target
                            if association['namingQuote']:
                                manual = [c for c in chosen if c in exact and exact[c][1]=='passage']
                                chosen = list(dict.fromkeys([*manual, target, *chosen]))
                            for item in impacts:
                                dst = item['target']
                                item['afterRank'] = chosen.index(dst)+1 if dst in chosen else None
                                item['afterCandidate'] = dst in pool
                            impacts.append(dict(**association, kind='association', mechanism='entityBridge',
                                                beforeRank=base.index(target)+1 if target in base else None,
                                                afterRank=chosen.index(target)+1, beforeCandidate=target in base_pool,
                                                afterCandidate=True, excerpt=chunks[target].text[:180]))
                if match:
                    protected = set(anchors) | positive
                    if association:
                        protected.add(association['target'])
                    variant = 'event' if mode == 'event' else 'retain'
                    chosen,pool,event_slot = apply_slot(engine,routes,match,chosen,pool,protected,negative,variant)
                    for item in impacts:
                        dst = item['target']
                        item['afterRank'] = chosen.index(dst)+1 if dst in chosen else None
                        item['afterCandidate'] = dst in pool
        sid = str(uuid4())
        db.execute('INSERT INTO reader_search VALUES (?,?,?,?,?,?)',
                   (sid, reader, corpus, question, np.asarray(cue, dtype=np.float32).tobytes(), json.dumps(chosen)))
        graph = query_subgraph(routes, traces, pool, chosen)
        evidence = identity_hits(engine, question) if engine is not None else {}
        results = [_chunk(chunks[c]) for c in chosen]
        for item in results:
            if item['id'] in evidence:
                item['identityEvidence'] = evidence[item['id']]
        return dict(searchId=sid, book=name, mode=mode, graph=graph, results=results,
                    baseResults=base, pool=pool, basePool=base_pool, links=links, impacts=impacts,
                    association=association,eventSlot=event_slot,
                    added=[c for c in pool if c not in base_pool], removed=[c for c in base_pool if c not in pool],
                    seconds=round(perf_counter() - started, 4))
