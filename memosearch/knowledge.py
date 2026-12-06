"""Manually curated, auditable alias and event seeds for first-version demo.

These are NOT automatically extracted facts and are labeled as such in UI.
They function as light scaffolding while automatic IE is out of scope.
"""
from __future__ import annotations
import re
import networkx as nx

# Avoid overly ambiguous single-word honorifics such as 太太、二爷、老太太.
ALIASES: dict[str, list[str]] = {
    "贾宝玉": ["贾宝玉", "宝玉", "怡红公子", "宝二爷"],
    "林黛玉": ["林黛玉", "黛玉", "林妹妹", "颦颦", "颦儿", "潇湘妃子"],
    "薛宝钗": ["薛宝钗", "宝钗", "宝姐姐", "蘅芜君"],
    "王熙凤": ["王熙凤", "熙凤", "凤姐", "凤辣子", "凤丫头"],
    "贾母": ["贾母", "史太君", "老祖宗"],
    "贾政": ["贾政", "政老爷"],
    "王夫人": ["王夫人"],
    "贾环": ["贾环", "环哥儿"],
    "贾琏": ["贾琏", "琏二爷"],
    "贾元春": ["贾元春", "元春", "元妃"],
    "刘姥姥": ["刘姥姥", "刘老老", "村姥姥"],
    "秦可卿": ["秦可卿", "可卿"],
    "袭人": ["袭人", "花袭人"],
    "晴雯": ["晴雯"],
    "金钏": ["金钏", "金钏儿", "金釧", "金釧兒"],
    "蒋玉菡": ["蒋玉菡", "琪官"],
    "史湘云": ["史湘云", "湘云"],
    "探春": ["贾探春", "探春"],
    "贾雨村": ["贾雨村", "雨村"],
    "甄士隐": ["甄士隐", "士隐"],
    "香菱": ["香菱", "英莲", "甄英莲"],
}

# Curated event seeds must not be mistaken for automatically inferred causality.
EVENTS = [
    {"id": "meeting", "name": "宝黛初见与摔玉", "chapters": [3], "people": ["贾宝玉", "林黛玉", "贾母"], "clues": ["摔", "颦", "表字", "通灵", "初见"]},
    {"id": "liulaolao1", "name": "刘姥姥初进荣国府", "chapters": [6], "people": ["刘姥姥", "王熙凤"], "clues": ["刘姥姥", "刘老老", "村姥姥"]},
    {"id": "qin", "name": "秦可卿去世与协理宁国府", "chapters": [13], "people": ["秦可卿", "王熙凤"], "clues": ["秦可卿", "可卿", "协理", "寧國府", "宁国府"]},
    {"id": "yuanchun", "name": "元春省亲", "chapters": [17, 18], "people": ["贾元春", "贾宝玉"], "clues": ["省亲", "归省", "元妃", "元春"]},
    {"id": "flower", "name": "黛玉葬花", "chapters": [27], "people": ["林黛玉"], "clues": ["葬花", "埋香", "残红", "花冢"]},
    {"id": "jiang", "name": "宝玉与蒋玉菡交往", "chapters": [28], "people": ["贾宝玉", "蒋玉菡"], "clues": ["蒋玉菡", "琪官", "汗巾", "茜香罗"]},
    {"id": "jinchuan", "name": "金钏事件", "chapters": [30, 32], "people": ["金钏", "贾宝玉", "王夫人"], "clues": ["金钏", "金釧", "投井", "含耻", "含恥"]},
    {"id": "beating", "name": "宝玉挨打", "chapters": [33, 34], "people": ["贾宝玉", "贾政", "贾环", "金钏", "蒋玉菡"], "clues": ["笞挞", "笞撻", "挨打", "打", "忠顺"]},
    {"id": "liulaolao2", "name": "刘姥姥游大观园", "chapters": [39, 40, 41], "people": ["刘姥姥", "贾母", "王熙凤"], "clues": ["刘姥姥", "刘老老", "村姥姥", "大观园", "牙牌令"]},
]


def mentioned_entities(text: str) -> list[str]:
    found = []
    for canonical, aliases in ALIASES.items():
        if any(alias in text for alias in aliases):
            found.append(canonical)
    return found


def expand_query_aliases(text: str) -> str:
    # Only add canonical names for aliases actually appearing in the user query.
    matches = mentioned_entities(text)
    return text + (" " + " ".join(matches) if matches else "")


def build_memory_graph(chunks) -> nx.Graph:
    graph = nx.Graph()
    chapter_map = {}
    for chunk in chunks:
        graph.add_node("c:" + chunk.id, type="chunk", title=f"第{chunk.chapter}回 · {chunk.id}", chunk_id=chunk.id)
        chunk.entities = mentioned_entities(chunk.text)
        chapter_map.setdefault(chunk.chapter, []).append(chunk)
        for person in chunk.entities:
            e_id = "e:" + person
            graph.add_node(e_id, type="entity", title=person)
            graph.add_edge("c:" + chunk.id, e_id, weight=1.0, relation="提及")

    for event in EVENTS:
        e_id = "v:" + event["id"]
        found_anchors = []
        for chap in event["chapters"]:
            pool = chapter_map.get(chap, [])
            scored = sorted(pool, key=lambda c: sum(term in c.text for term in event["clues"]), reverse=True)
            # At most two anchored chunks per event/chapter.
            found_anchors.extend([c for c in scored[:2] if any(term in c.text for term in event["clues"])])
        if not found_anchors:
            continue
        graph.add_node(e_id, type="event", title=event["name"] + "（人工事件种子）")
        for c in found_anchors:
            graph.add_edge(e_id, "c:" + c.id, weight=3.0, relation="事件出处")
        for person in event["people"]:
            p_id = "e:" + person
            graph.add_node(p_id, type="entity", title=person)
            graph.add_edge(e_id, p_id, weight=1.8, relation="事件参与者（人工标注）")
    return graph
