"""Local neural NER/SRL with offset-preserving, resumable corpus annotations."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time
from .corpus import parse_chapters

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "annotations"
MODEL_ID = "CLOSE_TOK_POS_NER_SRL_DEP_SDP_CON_ELECTRA_SMALL_ZH"
PIPELINE_VERSION = "hanlp-srl-v1"


def corpus_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_path(text):
    return CACHE_DIR / f"{corpus_key(text)}-{PIPELINE_VERSION}.json"


def read_annotations(text):
    path = cache_path(text)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data.get("complete") and data.get("corpus_sha256") == corpus_key(text)
            and data.get("pipeline") == PIPELINE_VERSION and data.get("model") == MODEL_ID):
        return data
    return None


def sentences(text, max_chars=160):
    """Bound model input length; positions refer to the same bodies as chunks."""
    output = []
    for chapter, title, body in parse_chapters(text):
        for match in re.finditer(r"[^。！？\n]+[。！？]?", body):
            start, stop = match.span()
            while start < stop:
                end = min(start + max_chars, stop)
                if end < stop:
                    cut = max(body.rfind(p, start + max_chars // 2, end) for p in "，；、：")
                    if cut >= 0:
                        end = cut + 1
                a, b = start, end
                while a < b and body[a].isspace():
                    a += 1
                while b > a and body[b - 1].isspace():
                    b -= 1
                if a < b:
                    output.append(dict(id=f"s{chapter}_{a}", chapter=chapter, start=a,
                                       end=b, text=body[a:b]))
                start = end
    return output


def token_offsets(text, tokens):
    result, cursor = [], 0
    for token in tokens:
        start = text.find(token, cursor)
        if start < 0:
            raise ValueError(f"Model token cannot be aligned: {token!r}")
        result.append((start, start + len(token)))
        cursor = start + len(token)
    return result


def decode_sentence(sentence, tokens, entities, frames):
    offsets = token_offsets(sentence["text"], tokens)

    def span(start, end):
        if not 0 <= start < end <= len(offsets):
            raise ValueError("Invalid model span")
        a, b = offsets[start][0], offsets[end - 1][1]
        return dict(text=sentence["text"][a:b], start=sentence["start"] + a,
                    end=sentence["start"] + b)

    mentions = []
    for _, label, start, end in entities:
        if label.upper() in {"PERSON", "PER", "NR"}:
            mentions.append({**span(start, end), "label": label, "method": "HanLP NER"})
    events = []
    for frame in frames:
        predicates = [x for x in frame if x[1] == "PRED"]
        if not predicates:
            continue
        _, _, start, end = predicates[0]
        predicate = span(start, end)
        arguments = [{**span(a, b), "role": label} for _, label, a, b in frame if label != "PRED"]
        if arguments:
            events.append(dict(predicate=predicate, arguments=arguments, method="HanLP SRL"))
    return {**sentence, "mentions": mentions, "events": events}


def load_model(device=None):
    os.environ.setdefault("HANLP_HOME", str(ROOT / "models" / "hanlp"))
    os.environ.setdefault("HF_HOME", str(ROOT / "models" / "huggingface"))
    import hanlp
    import torch
    return hanlp.load(getattr(hanlp.pretrained.mtl, MODEL_ID),
                      devices=(0 if torch.cuda.is_available() else -1) if device is None else device)


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    for attempt in range(8):
        try:
            temp.replace(path)
            break
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * (attempt + 1))


def extract(text, progress=None, batch_size=16, device=None):
    """Run one writer per corpus. Completed batch JSONL permits interrupted resumes."""
    cached = read_annotations(text)
    if cached:
        if progress:
            progress(len(cached["sentences"]), len(cached["sentences"]), "读取缓存")
        return cached
    target = cache_path(text)
    target.parent.mkdir(parents=True, exist_ok=True)
    import filelock
    with filelock.FileLock(str(target) + ".lock", timeout=1):
        cached = read_annotations(text)
        if cached:
            return cached
        units = sentences(text)
        journal = target.with_suffix(".jsonl")
        saved = {}
        if journal.exists():
            for line in journal.read_text(encoding="utf-8").splitlines():
                try:
                    record = json.loads(line)
                    saved[record["id"]] = record
                except (ValueError, KeyError):
                    continue  # A crash can leave one partial line; rewrite valid records below.
            journal.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in saved.values()), encoding="utf-8")
        pending = [s for s in units if s["id"] not in saved]
        if progress:
            progress(len(saved), len(units), "加载本地模型")
        model = load_model(device) if pending else None
        try:
            with journal.open("a", encoding="utf-8") as stream:
                for offset in range(0, len(pending), batch_size):
                    batch = pending[offset:offset + batch_size]
                    doc = model([s["text"] for s in batch], tasks=["ner/msra", "srl"])
                    tokens = doc.get("tok/fine", doc.get("tok"))
                    for index, sentence in enumerate(batch):
                        record = decode_sentence(sentence, tokens[index], doc["ner/msra"][index], doc["srl"][index])
                        saved[record["id"]] = record
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
                    if progress:
                        progress(len(saved), len(units), "人物识别与事件角色抽取")
        finally:
            del model
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        data = dict(complete=True, pipeline=PIPELINE_VERSION, model=MODEL_ID,
                    corpus_sha256=corpus_key(text), sentences=[saved[s["id"]] for s in units])
        atomic_json(target, data)
        return data
