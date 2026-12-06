"""Chapter parsing and offset-preserving chunking for Chinese novels."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import re

NUMBER_CHARS = "一二三四五六七八九十百千零〇两"
CHAPTER_PATTERN = re.compile(
    rf"(?m)^[ \t]*(第([{NUMBER_CHARS}0-9]+)回)[ \t]*([^\n\r]*)"
)
ENDINGS = set("。！？!?；;\n")


@dataclass
class Chunk:
    id: str
    chapter: int
    chapter_title: str
    start: int
    end: int
    text: str
    entities: list[str] | None = None

    def asdict(self):
        return asdict(self)


def chinese_number(s: str) -> int:
    if s.isdigit():
        return int(s)
    s = s.replace("〇", "零").replace("两", "二")
    nums = {c: i for i, c in enumerate("零一二三四五六七八九")}
    units = {"十": 10, "百": 100, "千": 1000}
    total, cur = 0, 0
    for ch in s:
        if ch in nums:
            cur = nums[ch]
        elif ch in units:
            total += (cur or 1) * units[ch]
            cur = 0
        else:
            raise ValueError(f"Unsupported Chinese numeral: {s}")
    return total + cur


def parse_chapters(raw: str) -> list[tuple[int, str, str]]:
    """Return (chapter number, title, content). One TXT with chapter headings.

    A plain TXT without headings is accepted as one document (chapter=1).
    Do not silently combine duplicate chapters from multiple editions.
    """
    text = raw.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    matches = list(CHAPTER_PATTERN.finditer(text))
    if not matches:
        return [(1, "未识别回目（整篇文本）", text.strip())] if text.strip() else []
    chapters = []
    for index, match in enumerate(matches):
        chapter_number = chinese_number(match.group(2))
        title = match.group(3).strip() or match.group(1)
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end():end].strip()
        if body:
            chapters.append((chapter_number, title, body))
    numbers = [n for n, _, _ in chapters]
    if len(numbers) != len(set(numbers)):
        raise ValueError("检测到重复回目：可能混入了不同版本，需先清洗语料。")
    return chapters


def chunk_chapter(chapter: int, title: str, content: str, size: int = 450, overlap: int = 75) -> list[Chunk]:
    if size < 100 or overlap < 0 or overlap >= size:
        raise ValueError("Chunk size must be >=100 and overlap < size")
    content = content.strip()
    result = []
    start, length = 0, len(content)
    while start < length:
        limit = min(length, start + size)
        end = limit
        if limit < length:
            # Respect nearby punctuation / paragraph boundaries when convenient.
            lower = max(start + int(size * 0.7), limit - 100)
            for i in range(limit - 1, lower - 1, -1):
                if content[i] in ENDINGS:
                    end = i + 1
                    break
        if end <= start:
            end = limit
        piece = content[start:end].strip()
        if piece:
            piece_start = start + len(content[start:end]) - len(content[start:end].lstrip())
            piece_end = piece_start + len(piece)
            result.append(Chunk(
                id=f"ch{chapter:03d}_{len(result):04d}", chapter=chapter,
                chapter_title=title, start=piece_start, end=piece_end, text=piece
            ))
        if end >= length:
            break
        start = max(start + 1, end - overlap)
    return result


def make_chunks(raw: str, size: int = 450, overlap: int = 75) -> list[Chunk]:
    chapters = parse_chapters(raw)
    output = []
    for number, title, content in chapters:
        output.extend(chunk_chapter(number, title, content, size=size, overlap=overlap))
    return output
