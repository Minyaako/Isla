"""Evidence-backed entity resolution and automatic event memory graph.

This module deliberately does not import the manual ALIASES or EVENTS tables.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import re
import networkx as nx

GRAPH_VERSION = "evidence-graph-v4"
TITLE_PATTERN = re.compile(r"[\u3400-\u9fff][一二三四五六七八九十]?(?:叔叔|叔|爷|奶奶|姑娘|姐姐|妹妹|公子)")

AMBIGUOUS = {"太太", "老爷", "二爷", "大爷", "奶奶", "姑娘", "小姐", "公子", "夫人", "老太太", "姐姐", "妹妹", "哥哥", "兄弟"}
GENERIC = {"小厮", "丫头", "丫鬟", "婆子", "媳妇", "众人", "众姐妹", "父亲", "母亲", "祖母", "女儿", "儿子", "半日", "一日", "今日", "明日", "昨日", "如今", "次日", "半晌", "一时"}
GENERIC.update({"银子", "小丫头", "小丫鬟", "明儿", "后儿", "今儿", "昨儿", "银两", "金子", "才刚", "刚才", "方才"})
GENERIC.update({"素日", "伏侍", "回明", "真真", "绢子", "成日", "偏生", "巴巴儿", "劳乏", "作践", "热闹", "益发"})
SURNAMES = set("赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜谢邹喻柏水窦章云苏潘葛范彭郎鲁韦昌马苗方俞任袁柳史唐费廉岑薛雷贺倪汤滕殷罗毕郝安常乐于傅皮卞齐康伍余元卜顾孟平黄和穆萧尹姚邵湛汪祁毛禹狄米贝明臧计伏成戴宋茅庞熊纪舒屈项祝董梁杜阮蓝闵季贾路娄江童颜郭梅盛林刁钟徐邱骆高夏蔡田樊胡凌霍虞万支柯管卢莫经房裘缪解应宗丁宣邓郁单杭洪包诸左石崔龚程甄宁冉牛白通燕冀浦尚温庄晏柴瞿阎连习艾鱼容向古易廖庾终居衡步都耿满弘匡国文寇广禄阙东欧殳沃利蔚越夔隆师巩厍聂晁勾敖融冷訾辛阚简饶曾关查荆红游竺权逯盖益桓公")
SPEECH = {"说", "道", "说道", "笑道", "问", "答", "笑", "听", "想", "知道", "有", "是", "叫", "觉得"}
SURNAMES.update("陆许刘孙马冯")


def valid_name(name):
    return (bool(re.fullmatch(r"[\u3400-\u9fff]{2,6}", name))
            and not re.fullmatch(r"[零〇一二三四五六七八九十百千万两]+", name)
            and name not in AMBIGUOUS | GENERIC and not name.endswith(("府", "寺", "庙", "园", "阁")))


class EntityResolver:
    def __init__(self, records):
        self.counts = Counter(m["text"] for r in records for m in r["mentions"] if valid_name(m["text"]))
        self.names = set(self.counts)
        # Some neural spans swallow a conjunction. Require independent support before
        # treating a rare conjunction-prefixed span as a full name.
        self.names = {n for n in self.names if not (len(n) > 2 and n[0] in "和与及同"
                      and n[1:] in self.counts and self.counts[n] <= 2 < self.counts[n[1:]])}
        self.candidates = defaultdict(set)
        self.evidence = {}
        self.titles = set()
        # Recover named/ranked forms without turning bare 二叔、姑娘 into identities.
        prefixes = {n[1] if len(n) == 3 and n[0] in SURNAMES else n[0]
                    for n in self.names if self.counts[n] >= 3}
        for record in records:
            for match in TITLE_PATTERN.finditer(record['text']):
                title = match.group()
                if title[0] in prefixes and title[0] not in '一二三四五六七八九十这那你我他她大小老':
                    self.titles.add(title)
        self.names.update(self.titles)
        # Only one-character surname + a two-character name; avoid arbitrary substring merges.
        for full in self.names:
            if len(full) == 3 and full[0] in SURNAMES and full[1:] in self.names:
                self.candidates[full[1:]].add(full)
        # Explicit apposition in the actual text, not a novel-specific alias list.
        for record in records:
            pattern = r"([\u3400-\u9fff]{2,4})[，,（(]?(?:又名|本名|原名|别名|别号|字)[‘'“\"]?([\u3400-\u9fff]{2,4})(?=[，。；：、’'”\"）)\s])"
            for match in re.finditer(pattern, record["text"]):
                left, right = match.groups()
                if left in self.names and valid_name(right):
                    self.names.add(right)
                    self.candidates[right].add(left)
                    self.evidence[(right, left)] = dict(chapter=record["chapter"], text=record["text"], method="原文明示别名")
        # Direct address: “嘱咐宝玉道：‘宝二叔，…’” provides a local alias witness.
        for record in records:
            for title in self.titles:
                pattern = r'(?:嘱咐|告诉|对|向)([\u3400-\u9fff]{2,4})(?:说道|道|说)[：:]?[“‘"\']?' + re.escape(title) + r'[，,！!：:]'
                for match in re.finditer(pattern, record['text']):
                    target = match.group(1)
                    if target in self.names and target not in self.titles and target != title:
                        self.candidates[title].add(target)
                        self.evidence[(title, target)] = dict(chapter=record['chapter'], text=record['text'], method='原文直接称呼证据')
        self.pattern = re.compile("|".join(re.escape(n) for n in sorted(self.names, key=lambda x: (-len(x), x)))) if self.names else None

    def resolve(self, surface, context=""):
        candidates = sorted(self.candidates.get(surface, ()))
        if len(candidates) == 1:
            name = candidates[0]
            method = self.evidence.get((surface, name), {}).get("method", "唯一姓氏后缀候选（规则推断）")
            if surface in self.titles and name not in self.titles:
                resolved, basis = self.resolve(name, context)
                return resolved, method + ' → ' + name + '；' + basis
            return name, method
        if len(candidates) > 1:
            local = [c for c in candidates if c in context]
            if len(local) == 1:
                return local[0], "近邻原句唯一候选（规则推断）"
            if not local:
                neighbors = {m.group() for m in self.find(context)} - {surface}
                scores = []
                for candidate in candidates:
                    support = sorted(n for n in neighbors if n not in candidates
                                     and len(n) >= 2 and n.startswith(candidate[0]))
                    # OCR variants such as 士/土 cannot count as two independent people.
                    support = [n for j, n in enumerate(support) if not any(
                        len(n) >= 3 and len(n) == len(prior)
                        and sum(a != b for a, b in zip(n, prior)) <= 1
                        for prior in support[:j])]
                    scores.append((len(support), candidate, support))
                scores.sort(reverse=True)
                if scores[0][0] >= 2 and scores[1][0] == 0:
                    _, name, support = scores[0]
                    return name, "局部家族人物支持（规则推断）：" + " / ".join(support)
            return surface, "歧义未决：" + " / ".join(candidates)
        return surface, "称谓已识别，身份未决" if surface in self.titles else "同名归一"

    def find(self, text):
        return list(self.pattern.finditer(text)) if self.pattern else []

    def query_entities(self, query):
        return list(dict.fromkeys(self.resolve(m.group(), query)[0] for m in self.find(query)))

    def expand(self, query):
        entities = self.query_entities(query)
        forms = set(entities)
        for name in self.names:
            if self.resolve(name, query)[0] in entities:
                forms.add(name)
        return query + " " + " ".join(sorted(forms)) if forms else query


def build_auto_graph(chunks, annotations, max_chapter=120):
    records = [r for r in annotations["sentences"] if r["chapter"] <= max_chapter]
    resolver = EntityResolver(records)
    graph = nx.Graph()
    chunk_map = defaultdict(list)
    entity_mentions = defaultdict(list)
    event_records = []
    for c in chunks:
        if c.chapter <= max_chapter:
            graph.add_node("c:" + c.id, type="chunk", title=f"第{c.chapter}回 · {c.id}", chunk_id=c.id, chapter=c.chapter)
            chunk_map[c.chapter].append(c)

    previous = {}
    for record in records:
        chapter = record["chapter"]
        # Match model-discovered names in original text to recover repeated mentions missed by NER.
        # This is labelled dictionary propagation, never reported as a fresh model prediction.
        neural_spans = {(m["start"], m["end"]) for m in record["mentions"]}
        mentions = []
        context = record["text"] + previous.get(chapter, "")
        for match in resolver.find(record["text"]):
            # A dictionary substring inside an object name is not a person mention.
            if match.group() == "宝玉" and (record["text"][max(0, match.start()-2):match.start()] == "通灵"
                    or re.search(r"(?:带着|项圈[、，])$", record["text"][:match.start()])):
                continue
            a, b = record["start"] + match.start(), record["start"] + match.end()
            explicit_alias = any(alias == match.group() for alias, _ in resolver.evidence)
            if (a, b) not in neural_spans and resolver.counts[match.group()] < 3 and not explicit_alias and match.group() not in resolver.titles:
                continue  # Do not amplify a singleton neural mistake throughout the corpus.
            canonical, basis = resolver.resolve(match.group(), context)
            mention = dict(surface=match.group(), canonical=canonical, start=a, end=b,
                           chapter=chapter, sentence=record["text"], resolution=basis,
                           recognition="HanLP NER" if (a, b) in neural_spans else "称谓模式识别" if match.group() in resolver.titles else "模型实体词表回填")
            mention['alias_evidence'] = [e for (alias, _), e in resolver.evidence.items() if alias == match.group()]
            mentions.append(mention)
            entity_mentions[canonical].append(mention)
            node = "e:" + canonical
            if node not in graph:
                graph.add_node(node, type="entity", title=canonical, chapter=chapter, source="automatic")
            for chunk in chunk_map[chapter]:
                if chunk.start <= a and b <= chunk.end:
                    graph.add_edge("c:" + chunk.id, node, weight=1.0, relation="原文提及", chapter=chapter)
        previous[chapter] = (previous.get(chapter, "") + record["text"])[-600:]

        for ordinal, event in enumerate(record["events"]):
            predicate = event["predicate"]
            participants = []
            for argument in event["arguments"]:
                for mention in mentions:
                    if argument["start"] <= mention["start"] and mention["end"] <= argument["end"]:
                        participants.append(dict(entity=mention["canonical"], role=argument["role"]))
            # Unresolved pronouns stay in arguments, never invent named participants.
            if not participants or predicate["text"] in SPEECH:
                continue
            evidence_start = min([predicate["start"]] + [a["start"] for a in event["arguments"]])
            evidence_end = max([predicate["end"]] + [a["end"] for a in event["arguments"]])
            anchors = [c for c in chunk_map[chapter]
                       if c.start <= predicate["start"] and predicate["end"] <= c.end]
            if not anchors:
                continue
            subject = next((a["text"] for a in event["arguments"] if a["role"] == "ARG0"), "")
            obj = next((a["text"] for a in event["arguments"] if a["role"] == "ARG1"), "")
            title = f"{subject[:10]} · {predicate['text']} · {obj[:12]}".strip(" ·")
            node = f"v:auto:{record['id']}:{ordinal}"
            detail = dict(id=node, title=title, chapter=chapter, text=record["text"],
                          start=evidence_start, end=evidence_end, predicate=predicate,
                          arguments=event["arguments"], participants=participants, source="HanLP SRL")
            event_records.append(detail)
            graph.add_node(node, type="event", title=title, chapter=chapter, source="automatic", detail=detail)
            for chunk in anchors:
                graph.add_edge(node, "c:" + chunk.id, weight=2.0, relation="自动事件出处", chapter=chapter)
            by_entity = defaultdict(set)
            for p in participants:
                by_entity[p["entity"]].add(p["role"])
            for entity, roles in by_entity.items():
                graph.add_edge(node, "e:" + entity, weight=1.2, relation="/".join(sorted(roles)), chapter=chapter)
    return graph, resolver, dict(entity_mentions), event_records
