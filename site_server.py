"""Loopback-only API and static UI for the merged MemoSearch site."""
from __future__ import annotations
import argparse
from collections import OrderedDict, Counter
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

from memosearch.corpus import parse_chapters
from memosearch.extraction import read_annotations, corpus_key, cache_path
from memosearch.retrieval import MemoSearch, SearchHit

ROOT = Path(__file__).resolve().parent
MAX_BODY = 12 * 1024 * 1024
SOURCE = "https://github.com/hankinghu/literature-books/blob/master/%E7%BA%A2%E6%A5%BC%E6%A2%A6.txt"


def imported_text(content, filename):
    if len(content) > 2_000_000:
        raise ValueError("语料超过 200 万字符，请分卷导入")
    if filename.lower().endswith(".json"):
        data = json.loads(content)
        rows = data if isinstance(data, list) else data.get("chapters") if isinstance(data, dict) else None
        if not isinstance(rows, list) or not rows:
            raise ValueError("JSON 需要章节数组，或包含 chapters 数组")
        chapters, seen = [], set()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("每章必须是对象")
            number = int(row.get("number", row.get("id", 0)))
            if number < 1 or number > 10000 or number in seen:
                raise ValueError("回目编号无效或重复")
            seen.add(number)
            body = row.get("text")
            if body is None and isinstance(row.get("blocks"), list):
                body = "\n\n".join(b["text"] for b in row["blocks"] if isinstance(b, dict) and isinstance(b.get("text"), str))
            if not isinstance(body, str) or not body.strip():
                raise ValueError(f"第 {number} 回缺少正文")
            title = re.sub(r"^第[^回章]+[回章]\s*", "", str(row.get("title", ""))).replace("\n", " ").replace("\r", " ")
            chapters.append((number, f"第{number}回 {title}\n{body.strip()}"))
        content = "\n\n".join(s for _, s in sorted(chapters))
    content = re.sub(r"(?m)^[ \t]*第([零〇一二三四五六七八九十百千两0-9]+)章", r"第\1回", content)
    content = content.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    if not content.strip() or not parse_chapters(content):
        raise ValueError("没有可检索正文")
    if len(content) > 2_000_000:
        raise ValueError("语料超过 200 万字符")
    return content


class Store:
    def __init__(self):
        self.lock = threading.RLock()
        self.corpora = OrderedDict()
        self.engines = OrderedDict()
        self.jobs = {}
        from memosearch.fact_jobs import FactJobs
        self.fact_jobs = FactJobs()

    def add(self, text, name, kind, source=None):
        key = corpus_key(text + "\0" + json.dumps([name, kind, source], ensure_ascii=False))
        self.corpora[key] = dict(text=text, name=name, kind=kind, source=source)
        self.corpora.move_to_end(key)
        while len(self.corpora) > 8:
            expired, _ = self.corpora.popitem(last=False)
            for engine_key in list(self.engines):
                if engine_key[0] == expired:
                    del self.engines[engine_key]
        return key

    def corpus(self, key):
        if key not in self.corpora:
            raise ValueError("语料会话已过期，请重新载入")
        self.corpora.move_to_end(key)
        return self.corpora[key]

    def engine(self, key, mode):
        corpus = self.corpus(key)
        if mode not in {"auto", "manual"}:
            raise ValueError("请选择自动图或人工基线")
        cache_key = (key, mode)
        if cache_key not in self.engines:
            annotations = read_annotations(corpus["text"]) if mode == "auto" else None
            if mode == "auto" and annotations is None:
                raise ValueError("当前语料尚未完成自动抽取，请构建自动图或使用人工基线")
            self.engines[cache_key] = MemoSearch(corpus["text"], overlap=80, annotations=annotations)
            from memosearch.semantic import attach
            attach(self.engines[cache_key])
            from memosearch.reranker import ready, score
            if ready():
                self.engines[cache_key].reranker = score
            from memosearch.question_evidence import ready as answer_ready
            from memosearch.relation_evidence import rank as answer_rank
            if answer_ready():
                self.engines[cache_key].answer_selector = answer_rank
            while len(self.engines) > 4:
                self.engines.popitem(last=False)
        self.engines.move_to_end(cache_key)
        return self.engines[cache_key]

    def info(self, key):
        c = self.corpus(key)
        chapters = parse_chapters(c["text"])
        ready = read_annotations(c["text"]) is not None
        return dict(corpus=key, name=c["name"], kind=c["kind"], source=c["source"],
                    chapters=len(chapters), max_chapter=max(n for n, _, _ in chapters),
                    characters=len(c["text"]), automatic_ready=ready, mode="auto" if ready else "manual")

    def job(self, key):
        corpus = self.corpus(key)
        process = self.jobs.get(key)
        if process is not None and process.poll() is None:
            path = cache_path(corpus["text"]).with_suffix(".status.json")
            try:
                status = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                status = {}
            # Never show a previous run's complete/failed marker as this run's outcome.
            return {**status, "state": "running"}
        if read_annotations(corpus["text"]) is not None:
            return dict(state="complete")
        return dict(state="failed" if process is not None else "idle",
                    message="抽取进程未完成；已完成批次保留，可重试。" if process is not None else "尚未构建")

    def start_job(self, key):
        state = self.job(key)
        if state["state"] in {"running", "complete"}:
            return state
        if any(p.poll() is None for p in self.jobs.values()):
            raise ValueError("已有语料正在抽取，请等待完成后再构建")
        folder = ROOT / "data" / "site_uploads"
        folder.mkdir(exist_ok=True)
        path = folder / f"{key}.txt"
        path.write_text(self.corpus(key)["text"], encoding="utf-8")
        python = ROOT / ".venv" / "Scripts" / "python.exe"
        with (folder / f"{key}.log").open("w", encoding="utf-8") as log:
            self.jobs[key] = subprocess.Popen([str(python if python.exists() else sys.executable),
                str(ROOT / "build_annotations.py"), str(path), "--batch-size", "32"], cwd=ROOT,
                stdout=log, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return dict(state="running", current=0, total=None)


def scope_graph(engine, cap):
    graph = engine.graph_scope(cap)[0]
    if engine.annotations is not None:
        return graph
    chunks = {"c:" + c.id for c in engine.chunks if c.chapter <= cap}
    neighbours = {n for c in chunks for n in graph.neighbors(c)}
    return graph.subgraph(chunks | neighbours)


def network_payload(graph, hits):
    chunks = ["c:" + h.chunk.id for h in hits[:5]]
    counts = Counter(n for c in chunks for n in graph.neighbors(c) if not n.startswith("c:"))
    # Include both people and events when available. Every rendered edge comes from the graph.
    people = [n for n, _ in counts.most_common() if n.startswith("e:")][:4]
    events = [n for n, _ in counts.most_common() if n.startswith("v:")][:4]
    selected = chunks + people + events
    nodes = [dict(id=n, label=graph.nodes[n]["title"], type=graph.nodes[n]["type"],
                  chunk=graph.nodes[n].get("chunk_id")) for n in selected]
    edges = [dict(source=u, target=v, relation=d.get("relation", "关联"))
             for u, v, d in graph.subgraph(selected).edges(data=True)]
    return dict(nodes=nodes, edges=edges)


def dispatch(store, route, body, *, progress=None):
    if route.startswith("/api/reader/"):
        from memosearch.reader_memory import ReaderMemory
        if not hasattr(store, "reader_memory"):
            store.reader_memory = ReaderMemory()
        return store.reader_memory.dispatch(route.removeprefix("/api/reader/"), body, progress=progress)
    if route == "/api/load":
        kind = body.get("kind", "full")
        if kind in {"full", "sample"}:
            path = ROOT / "data" / ("hongloumeng.txt" if kind == "full" else "demo_paraphrase.txt")
            key = store.add(path.read_text(encoding="utf-8"), "《红楼梦》120 回原文" if kind == "full" else "人工剧情小样例", kind, SOURCE if kind == "full" else None)
        elif kind == "upload":
            name = str(body.get("filename", "自定义语料"))[:200]
            content = body.get("content")
            if not isinstance(content, str):
                raise ValueError("缺少文件文本")
            key = store.add(imported_text(content, name), name, "upload")
        else:
            raise ValueError("未知语料类型")
        return store.info(key)
    key = body.get("corpus", "")
    corpus = store.corpus(key)
    if route in {'/api/facts','/api/facts-status'}:
        cap=int(body.get('cap',120))
        if not 1<=cap<=10000:raise ValueError('阅读范围无效')
        return store.fact_jobs.request(corpus['text'],body.get('query',''),cap,start=route=='/api/facts')
    if route == "/api/build":
        return store.start_job(key)
    if route == "/api/job":
        return store.job(key)
    mode = body.get("mode", "auto")
    engine = store.engine(key, mode)
    cap = int(body.get("cap", 120))
    if cap < 1 or cap > 10000:
        raise ValueError("阅读回目范围无效")
    if route == "/api/episode-search":
        from copy import copy
        from memosearch.episode_routes import EpisodeRoutes
        from memosearch import qwen_embedding as emb
        variants = {'direct': (False, False), 'graph': (True, False),
                    'episode': (False, True), 'both': (True, True)}
        variant = body.get('variant', 'both')
        query = str(body.get('query', '')).strip()
        if variant not in variants or not 1 <= len(query) <= 500:
            raise ValueError('检索方式或问题无效')
        scoped = copy(engine)
        if not emb.attach(scoped):
            raise ValueError('需要当前语料的语义索引')
        experiment = EpisodeRoutes(scoped, cap)
        result = experiment.search(query, emb.query_vector(query), *variants[variant])
        return dict(variant=variant, results=[scoped.by_id[c].asdict() for c in result['top']],
                    trace=result)
    graph = scope_graph(engine, cap)
    if route == "/api/search":
        query = str(body.get("query", "")).strip()
        if not query or len(query) > 500:
            raise ValueError("请输入 1–500 字的查询")
        start = time.perf_counter()
        requested = body.get('retrieval', 'hybrid')
        if requested not in {'lexical','hybrid','rerank','qwen','qwen_hybrid','memory','detail'}:
            raise ValueError('未知检索方式')
        if requested in {'qwen','qwen_hybrid','memory','detail'}:
            from copy import copy
            from memosearch.qwen_embedding import attach
            # Each request has its own embedding binding; concurrent baseline requests stay unchanged.
            engine = copy(engine)
            if not attach(engine):
                raise ValueError('当前语料没有 Qwen 向量索引，请先运行 evaluate_embedding_swap.py 构建全文索引')
        use_semantic = requested != 'lexical'
        use_reranker = requested == 'rerank' and engine.reranker is not None
        if requested in {'memory','detail'}:
            engine.answer_selector = None
        if requested == 'detail':
            from memosearch.detail_rank import search_details
            direct = search_details(engine, query, cap)
        else:
            direct = engine.search(query, max_chapter=cap, top_k=6, use_semantic=use_semantic, use_reranker=use_reranker, dense_only=requested=='qwen')
        split = time.perf_counter()
        memory_trace=[];focus=[]
        if requested in {'memory','detail'}:
            from memosearch.associative_recall import AssociativeRecall, focused_sentences
            from memosearch.qwen_embedding import encode, INSTRUCTION
            # Cache corpus-derived graph on the persistent engine, not the request copy.
            base_engine=store.engine(key,mode)
            if not hasattr(base_engine,'associative_recall'):
                base_engine.associative_recall=AssociativeRecall(base_engine)
            from copy import copy
            recall=copy(base_engine.associative_recall);recall.engine=engine
            rows,memory_trace=recall.search(query,cap,6,facets=True)
            if body.get('focus',True):focus=focused_sentences(rows,query,encode,query_prefix=INSTRUCTION)
            associated=[]
            for row in rows:
                c=engine.by_id[row['chunk']['id']]
                path=[]
                for edge in row['association_path']:
                    if not path:path.append(edge['source'])
                    path.extend([' / '.join(edge['cues']),edge['target']])
                associated.append(SearchHit(c,row['score'],None,float(bool(path)),path))
        else:
            associated = engine.search(query, max_chapter=cap, associated=True, top_k=6, use_semantic=use_semantic, use_reranker=use_reranker, dense_only=requested=='qwen')
        end = time.perf_counter()
        _, _, mentions, events = engine.graph_scope(cap)
        from memosearch.relation_evidence import intent
        from memosearch.provenance import is_origin_query
        question_intent = intent(query) if use_semantic and requested not in {'memory','detail'} and not is_origin_query(query) else 'relevance'
        answer_count = sum(h.answer_evidence is not None for h in direct)
        focus_by_id={r['chunk']['id']:r for r in focus}
        network=network_payload(graph,associated)
        if requested in {'memory','detail'}:
            shown={h.chunk.id for h in associated}
            active=[e for e in memory_trace if e['target'] in shown]
            shown.update(e['source'] for e in active)
            network=dict(nodes=[dict(id='c:'+cid,label=f'第{engine.by_id[cid].chapter}回 · {cid}',type='chunk',chunk=cid) for cid in sorted(shown)],
                         edges=[dict(source='c:'+e['source'],target='c:'+e['target'],relation='线索：'+' / '.join(e['cues'])) for e in active])
        return dict(direct=[asdict(h) for h in direct], associated=[asdict(h)|dict(highlights=focus_by_id.get(h.chunk.id,{}).get('highlights',[])) for h in associated],
                    memory_trace=memory_trace,
                    question_plan=dict(intent=question_intent,
                                       evidence_count=answer_count,
                                       status='candidates' if answer_count else 'no_supported_selection' if question_intent!='relevance' else 'standard'),
                    timing=dict(direct=round((split-start)*1000), associated=round((end-split)*1000)),
                    network=network, mode=mode,
                    semantic_ready=engine.embedding_vectors is not None,
                    reranker_ready=engine.reranker is not None,
                    retrieval=requested if requested in {'qwen','qwen_hybrid','memory','detail'} else 'rerank' if use_reranker else 'hybrid' if use_semantic and engine.embedding_vectors is not None else 'lexical',
                    metrics=dict(chapters=len({c.chapter for c in engine.chunks if c.chapter <= cap}),
                                 chunks=sum(c.chapter <= cap for c in engine.chunks),
                                 people=sum(d["type"] == "entity" for _, d in graph.nodes(data=True)),
                                 events=sum(d["type"] == "event" for _, d in graph.nodes(data=True))),
                    people=sorted(set(mentions) | {m['surface'] for rows in mentions.values() for m in rows if m.get('recognition') == '称谓模式识别'},
                                  key=lambda n: (-len(mentions.get(n, [])), n)))
    if route in {'/api/memory','/api/memory-export'}:
        if mode != 'auto':
            return dict(automatic=False,episodes=[],people=[],chapters=[],total=0,stats={})
        from memosearch.episodic import scoped_memory, VERSION
        memory=scoped_memory(engine,cap)
        if route=='/api/memory-export':
            return dict(version=VERSION,corpus_name=corpus['name'],max_chapter=cap,
                        episodes=memory.episodes,relation_policy='共同参与者/角色/谓词构成线索关联，不是因果或事件共指')
        if body.get('event'):
            return dict(automatic=True,**memory.related(str(body['event'])))
        offset=int(body.get('offset',0)); chapter=int(body.get('chapter',0))
        if offset<0 or chapter<0 or chapter>cap: raise ValueError('情景筛选范围无效')
        return dict(automatic=True,**memory.browse(str(body.get('person','')),str(body.get('predicate',''))[:80],chapter,offset))
    if route == "/api/chunk":
        c = engine.by_id.get(str(body.get("chunk", "")))
        if c is None or c.chapter > cap:
            raise ValueError("片段不在当前阅读范围")
        chapter = next((r for r in parse_chapters(corpus["text"]) if r[0] == c.chapter), None)
        return dict(chunk=asdict(c), text=chapter[2], source=corpus["source"], corpus_name=corpus["name"])
    if route in {"/api/evidence", "/api/export"}:
        if mode != "auto":
            return dict(mentions=[], events=[], total=0, automatic=False)
        _, _, mentions, events = engine.graph_scope(cap)
        if route == "/api/export":
            return dict(events=events, corpus_name=corpus["name"], max_chapter=cap, model="HanLP NER/SRL")
        person = str(body.get("person", ""))
        selected_mentions = mentions.get(person, [])
        if not selected_mentions:
            selected_mentions = [m for rows in mentions.values() for m in rows if m['surface'] == person]
            sentences = {(m['chapter'], m['sentence']) for m in selected_mentions}
            selected = [e for e in events if (e['chapter'], e['text']) in sentences]
        else:
            selected = [e for e in events if any(p["entity"] == person for p in e["participants"])]
        return dict(mentions=selected_mentions[:60], events=selected[:20], total=len(selected), automatic=True)
    raise ValueError("未知 API 路径")


class Handler(BaseHTTPRequestHandler):
    def stream_search(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def write(record):
            self.wfile.write((json.dumps(record, ensure_ascii=False) + '\n').encode('utf-8'))
            self.wfile.flush()

        def progress(stage, note, graph=None):
            record = dict(type='progress', stage=stage, note=note)
            if graph is not None:
                record['graph'] = graph
            write(record)

        try:
            progress('prepare', '已收到提问，正在准备本书的检索索引。')
            try:
                with self.server.store.lock:
                    result = dispatch(self.server.store, '/api/reader/search', body, progress=progress)
            except (ValueError, TypeError, KeyError) as error:
                write(dict(type='error', error=str(error)))
                return
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            except Exception:
                import traceback
                traceback.print_exc()
                write(dict(type='error', error='检索未完成，请重试或检查服务日志。'))
                return
            write(dict(type='result', result=result))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def reply(self, status, data, content_type="application/json; charset=utf-8"):
        encoded = json.dumps(data, ensure_ascii=False).encode("utf-8") if not isinstance(data, bytes) else data
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(encoded)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/health":
            return self.reply(200, {"status": "ok"})
        files = {"/": ("reader.html", "text/html; charset=utf-8"), "/index.html": ("reader.html", "text/html; charset=utf-8"),
                 "/classic": ("index.html", "text/html; charset=utf-8"),
                 "/articles": ("articles.html", "text/html; charset=utf-8"),
                 "/articles.js": ("articles.js", "text/javascript; charset=utf-8"),
                 "/article-file.js": ("article-file.js", "text/javascript; charset=utf-8"),
                 "/paper.pdf": ("paper.pdf", "application/pdf"),
                 "/reader.js": ("reader.js", "text/javascript; charset=utf-8"),
                 "/reader-field.js": ("reader-field.js", "text/javascript; charset=utf-8"),
                 "/reader-atlas.js": ("reader-atlas.js", "text/javascript; charset=utf-8"),
                 "/reader-atlas.css": ("reader-atlas.css", "text/css; charset=utf-8"),
                 "/reader-overview.json": ("reader-overview.json", "application/json; charset=utf-8"),
                 "/reader.css": ("reader.css", "text/css; charset=utf-8"),
                 "/app.js": ("app.js", "text/javascript; charset=utf-8"), "/styles.css": ("styles.css", "text/css; charset=utf-8"),
                 "/showcase.js": ("showcase.js", "text/javascript; charset=utf-8"),
                 "/showcase.css": ("showcase.css", "text/css; charset=utf-8")}
        if path not in files:
            return self.reply(404, {"error": "未找到资源"})
        filename, mime = files[path]
        self.reply(200, (ROOT / "site" / filename).read_bytes(), mime)

    def do_POST(self):
        origin = self.headers.get("Origin")
        host = self.headers.get("Host", "")
        expected = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if host not in expected or (origin and origin not in {f"http://{h}" for h in expected}):
            return self.reply(403, {"error": "仅接受本地页面请求"})
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.reply(415, {"error": "需要 JSON 请求"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                return self.reply(413, {"error": "请求过大或为空"})
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("请求必须为对象")
            route = urlsplit(self.path).path
            if route == '/api/reader/search' and 'application/x-ndjson' in self.headers.get('Accept', ''):
                return self.stream_search(body)
            with self.server.store.lock:
                result = dispatch(self.server.store, route, body)
            self.reply(200, result)
        except (ValueError, TypeError, KeyError) as error:
            self.reply(400, {"error": str(error)})
        except Exception:
            import traceback
            traceback.print_exc()
            self.reply(500, {"error": "服务处理失败，请检查服务日志"})


def make_server(port=8765):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.store = Store()
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = make_server(args.port)
    print(f"MemoSearch integrated site: http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
