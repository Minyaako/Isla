"""BM25 + optional contextual embedding + transparent graph expansion."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, replace
import math
import re
import networkx as nx
from .corpus import make_chunks, Chunk
from .knowledge import build_memory_graph, expand_query_aliases, mentioned_entities

try:
    import jieba
except ImportError:
    jieba = None


def tokenize(s: str) -> list[str]:
    s = s.lower()
    if jieba is not None:
        words = [w.strip() for w in jieba.lcut(s) if w.strip()]
        # Character bigrams increase robustness on historical / proper names.
    else:
        words = re.findall(r"[a-z0-9]+|[\u3400-\u9fff]{1,2}", s)
    bigrams = [run[i:i+2] for run in re.findall(r"[\u3400-\u9fff]+", s) for i in range(len(run)-1)]
    return words + bigrams


QUESTION_FILLER = re.compile("为什么|为何|怎么回事|此前|发生了|发生|哪些|什么|事情|这个|名字|是谁|谁给|谁|的前因|前因后果|到底|请问|怎么|如何|了|这个|的|？|[?，,。！!]")
LEXICAL_VARIANTS = (("挨打", "挨打", "捱打", "笞挞", "苔挞", "痛打", "毒打", "打死", "板子", "打"), ("撕扇", "撕扇", "撕"),
                    ("扑蝶", "扑蝶", "扑", "蝴蝶"), ("葬花", "葬花", "葬", "花冢"),
                    ("刘姥姥", "刘姥姥", "刘老老"))


def query_terms(query):
    cleaned = QUESTION_FILLER.sub(" ", query)
    terms = Counter(w for w in tokenize(cleaned) if re.fullmatch(r"[\w\u3400-\u9fff]+", w))
    for trigger, *variants in LEXICAL_VARIANTS:
        if trigger in query:
            for word in variants:
                for token in tokenize(word):
                    terms[token] = max(terms[token], 1)
    return terms


@dataclass
class SearchHit:
    chunk: Chunk
    score: float
    direct_rank: int | None
    assoc_score: float
    association_path: list[str]
    answer_evidence: dict | None = None


class MemoSearch:
    def __init__(self, raw_text: str, chunk_size: int = 450, overlap: int = 75, annotations=None):
        self.chunks = make_chunks(raw_text, size=chunk_size, overlap=overlap)
        if not self.chunks:
            raise ValueError("没有解析到文本片段。")
        self.annotations = annotations
        self._scopes = {}
        if annotations is not None:
            from .extraction import corpus_key
            if not annotations.get("complete") or annotations.get("corpus_sha256") != corpus_key(raw_text):
                raise ValueError("自动抽取缓存与当前语料不匹配")
            self.graph, self.resolver, self.entity_mentions, self.events = self.graph_scope(10**9)
        else:
            self.graph = build_memory_graph(self.chunks)
            self.resolver, self.entity_mentions, self.events = None, {}, []
        self.by_id = {c.id: c for c in self.chunks}
        self.doc_tokens = [tokenize(chunk.text) for chunk in self.chunks]
        self.tf = [Counter(words) for words in self.doc_tokens]
        self.title_tokens = [Counter(tokenize(c.chapter_title)) for c in self.chunks]
        self.df = Counter()
        for tokens in self.doc_tokens:
            self.df.update(set(tokens))
        self.lengths = [len(words) for words in self.doc_tokens]
        self.avglen = sum(self.lengths) / max(1, len(self.lengths))
        self.embedding_vectors = None
        self.embedding_model_id = None
        self.reranker = None
        self.answer_selector = None
        self._answer_cache = {}

    def answer_key(self, query, cap, semantic, reranker, dense):
        return (query, cap, semantic, reranker, dense, self.embedding_model_id)

    def graph_scope(self, max_chapter):
        if self.annotations is None:
            return self.graph, None, {}, []
        max_chapter = min(max_chapter, max(c.chapter for c in self.chunks))
        if max_chapter not in self._scopes:
            from .auto_graph import build_auto_graph
            if len(self._scopes) >= 3:
                self._scopes.pop(next(iter(self._scopes)))
            self._scopes[max_chapter] = build_auto_graph(self.chunks, self.annotations, max_chapter)
        return self._scopes[max_chapter]

    def build_embeddings(self, model_name: str = "BAAI/bge-small-zh-v1.5", batch_size: int = 16):
        """Optional neural retrieval; model will download on first use.

        Install sentence-transformers separately (requirements-embedding.txt).
        """
        import numpy as np
        from sentence_transformers import SentenceTransformer
        self.embedding_model = SentenceTransformer(model_name)
        self.embedding_vectors = self.embedding_model.encode(
            [c.text for c in self.chunks], batch_size=batch_size,
            normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)
        self.embedding_model_id = model_name

    def _allowed(self, max_chapter: int) -> list[int]:
        return [i for i, c in enumerate(self.chunks) if c.chapter <= max_chapter]

    def bm25(self, query: str, allowed: list[int], resolver=None) -> list[tuple[int, float]]:
        terms = query_terms(query)
        # Weight action/location clues more than a frequently mentioned protagonist.
        names = [m.group() for m in resolver.find(query)] if resolver is not None else mentioned_entities(query)
        person_terms = {w for name in names for w in tokenize(name)}
        has_clues = any(w not in person_terms and len(w) >= 2 and self.df.get(w, 0) for w in terms)
        if has_clues:
            for word in person_terms:
                if word in terms:
                    terms[word] *= 0.3
        expanded = resolver.expand(query) if resolver is not None else expand_query_aliases(query)
        # Alias expansion is weak evidence; do not drown rare event clues in names.
        for word in query_terms(expanded[len(query):]):
            if word not in terms:
                terms[word] = 0.25
        k1, b, N = 1.5, 0.75, len(self.chunks)
        scored = []
        for index in allowed:
            length, counts = self.lengths[index], self.tf[index]
            score = 0.0
            for word, qfreq in terms.items():
                df = self.df.get(word, 0)
                if not df:
                    continue
                idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
                freq = counts[word]
                score += min(qfreq, 2) * idf * freq * (k1 + 1) / (freq + k1 * (1 - b + b * length / self.avglen))
                if word in self.title_tokens[index]:
                    score += 0.8 * min(qfreq, 2) * idf
            # Prefer passages containing multiple substantive clues close together.
            # Rare literal words (e.g. an alias) are preserved even if jieba splits them.
            literals = re.findall(r"[\u3400-\u9fff]{2,}", QUESTION_FILLER.sub(" ", query))
            for literal in literals:
                if literal in self.chunks[index].text:
                    score += 4 * min(len(literal), 4)
            scored.append((index, score))
        return sorted(scored, key=lambda p: p[1], reverse=True)

    def semantic(self, query: str, allowed: list[int]) -> list[tuple[int, float]]:
        if self.embedding_vectors is None:
            return []
        vector = self.embedding_model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        return sorted([(i, float(self.embedding_vectors[i] @ vector)) for i in allowed], key=lambda p: p[1], reverse=True)

    def direct(self, query: str, max_chapter: int, top_k: int = 12, use_semantic=True, use_reranker=False, dense_only=False):
        from .relation_evidence import intent
        from .provenance import is_origin_query
        if not (use_semantic and self.answer_selector and intent(query) != 'relevance' and not is_origin_query(query)):
            return self._direct_candidates(query,max_chapter,top_k,use_semantic,use_reranker,dense_only)
        key=self.answer_key(query,max_chapter,use_semantic,use_reranker,dense_only)
        if key not in self._answer_cache:
            base=self._direct_candidates(query,max_chapter,max(30,top_k),use_semantic,use_reranker,dense_only)
            try:
                ranked,evidence=self.answer_selector(self,query,max_chapter,base)
            except (ValueError,RuntimeError,OSError) as error:
                import logging
                logging.getLogger(__name__).warning('Relation evidence selection failed; keeping recall: %s',error)
                return base[:top_k]
            if len(self._answer_cache)>=32:
                del self._answer_cache[next(iter(self._answer_cache))]
            self._answer_cache[key]=(ranked or base,evidence)
        return self._answer_cache[key][0][:top_k]

    def _direct_candidates(self, query: str, max_chapter: int, top_k: int = 12, use_semantic=True, use_reranker=False, dense_only=False):
        allowed = self._allowed(max_chapter)
        if not allowed:
            return []
        from .provenance import is_origin_query,rank as origin_rank
        if dense_only and (not use_semantic or self.embedding_vectors is None):
            raise ValueError('纯向量检索需要可用的语义索引')
        if is_origin_query(query):
            # Attribution questions need evidence-bearing adjacent chunks, not
            # only mentions of a concept or a named participant in the question.
            return [(i,1/(61+n)) for n,(i,_) in enumerate(origin_rank(self,query,allowed,use_semantic,hybrid=not dense_only)[:top_k])]
        if dense_only:
            if not use_semantic or self.embedding_vectors is None:
                raise ValueError('纯向量检索需要可用的语义索引')
            # Positive rank scores retain graph seeding without lexical interference.
            return [(i, 1/(61+rank)) for rank,(i,_) in enumerate(self.semantic(query,allowed)[:top_k])]
        resolver = self.graph_scope(max_chapter)[1] if self.annotations is not None else None
        bm = self.bm25(query, allowed, resolver)
        dense = self.semantic(query, allowed) if use_semantic else []
        # Reciprocal Rank Fusion. When no embedding is loaded, pure BM25.
        rrf = Counter()
        for rank, (index, score) in enumerate(bm[:50]):
            if score > 0:
                rrf[index] += 1 / (60 + rank + 1)
        for rank, (index, score) in enumerate(dense[:50]):
            rrf[index] += 1 / (60 + rank + 1)
        if use_reranker and self.reranker is not None and rrf:
            # Rerank the entire union, before any RRF top-k truncation.
            indices = list(rrf)
            passages = tuple(self.chunks[i].chapter_title + '。' + self.chunks[i].text for i in indices)
            relevance = self.reranker(query, passages)
            ordered = sorted(zip(indices,relevance), key=lambda item:item[1], reverse=True)
            # Preserve the existing positive rank-score contract for graph seeding.
            return [(i,1/(61+rank)) for rank,(i,_) in enumerate(ordered[:top_k])]
        return sorted(rrf.items(), key=lambda p: p[1], reverse=True)[:top_k]

    def search(self, query: str, max_chapter: int = 120, associated: bool = False, top_k: int = 5, use_semantic=True, use_reranker=False, dense_only=False) -> list[SearchHit]:
        source_graph, resolver, _, _ = self.graph_scope(max_chapter)
        direct_scores = self.direct(query, max_chapter, top_k=30, use_semantic=use_semantic, use_reranker=use_reranker, dense_only=dense_only)
        if not direct_scores:
            return []
        direct_rank = {index: rank + 1 for rank, (index, _) in enumerate(direct_scores)}
        # Keep direct scores in a stable, comparable range for this query.
        high = max(s for _, s in direct_scores) or 1
        fused = {index: s / high for index, s in direct_scores}
        assoc_values = Counter()
        paths = {}
        if associated:
            allowed_ids = {c.id for c in self.chunks if c.chapter <= max_chapter}
            # STRICT spoiler guard: do not allow future chapters in PageRank graph.
            allowed_nodes = set()
            for n, data in source_graph.nodes(data=True):
                if data.get("type") == "chunk" and data.get("chunk_id") not in allowed_ids:
                    continue
                allowed_nodes.add(n)
            graph = source_graph.subgraph(allowed_nodes)
            seed = Counter()
            for index, s in direct_scores[:5]:
                node = "c:" + self.chunks[index].id
                seed[node] += s / high
            for person in (resolver.query_entities(query) if resolver is not None else mentioned_entities(query)):
                entity_node = "e:" + person
                if entity_node in graph:
                    seed[entity_node] += 0.6
            total = sum(seed.values())
            if total:
                personalization = {n: seed.get(n, 0.0) / total for n in graph.nodes}
                # NetworkX PPR over all nodes may produce noise, so use a weak weight.
                ppr = nx.pagerank(graph, alpha=0.78, personalization=personalization, weight="weight", max_iter=150)
                eligible = [n for n in graph.nodes if n.startswith("c:") and n[2:] in allowed_ids]
                best = sorted(eligible, key=lambda n: ppr.get(n, 0), reverse=True)[:35]
                ceiling = max((ppr.get(n, 0) for n in best), default=1) or 1
                id_to_index = {chunk.id: i for i, chunk in enumerate(self.chunks)}
                for n in best:
                    index = id_to_index[n[2:]]
                    assoc_values[index] = ppr[n] / ceiling
                    try:
                        # Path from the strongest seed; not a causal proof.
                        origin = next(("c:" + self.chunks[i].id for i, _ in direct_scores[:5]
                                       if nx.has_path(graph, "c:" + self.chunks[i].id, n)), None)
                        if origin:
                            chain = nx.shortest_path(graph, origin, n)
                            if len(chain) <= 5:
                                paths[index] = [graph.nodes[x].get("title", x) for x in chain]
                    except (nx.NetworkXNoPath, nx.NodeNotFound):
                        pass
        for index, s in assoc_values.items():
            # Do not let distant association overwhelm direct lexical/semantic evidence.
            fused[index] = fused.get(index, 0.0) + 0.32 * s
        evidence=self._answer_cache.get(self.answer_key(query,max_chapter,use_semantic,use_reranker,dense_only),([],{}))[1]
        # Relation queries protect reviewed evidence, not arbitrary recall anchors.
        # Other queries retain the original comparison behavior.
        if associated:
            relation_checked=self.answer_key(query,max_chapter,use_semantic,use_reranker,dense_only) in self._answer_cache
            anchored = ([i for i,_ in direct_scores if i in evidence][:top_k] if relation_checked
                        else [i for i, _ in direct_scores[:min(2, top_k)]])
            rest = sorted(((i, s) for i, s in fused.items() if i not in anchored),
                          key=lambda x: x[1], reverse=True)
            ordered = [(i, fused[i]) for i in anchored] + rest[:max(0, top_k - len(anchored))]
        else:
            ordered = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
        def result_chunk(index):
            chunk = self.chunks[index]
            if self.annotations is None:
                return chunk
            node = "c:" + chunk.id
            entities = [source_graph.nodes[n]["title"] for n in source_graph.neighbors(node)
                        if n.startswith("e:")] if node in source_graph else []
            return replace(chunk, entities=entities)
        return [SearchHit(chunk=result_chunk(i), score=s, direct_rank=direct_rank.get(i),
                          assoc_score=float(assoc_values.get(i, 0)),
                          association_path=paths.get(i, []),answer_evidence=evidence.get(i)) for i, s in ordered]
