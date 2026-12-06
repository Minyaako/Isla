"""Retrieve introductions in the book for direct questions about a person's identity."""
from collections import OrderedDict, defaultdict
import re

from .auto_graph import SURNAMES


HAN = r'[\u3400-\u9fff]'
NAME = HAN + r'{2,5}'
PROMPT = re.compile(
    rf'(?:请问)?(?:[《][^》]+[》](?:里|中)(?:的)?)?(?:'
    rf'(?P<subject>{NAME})[，,]?(?:到底|究竟)?(?:是谁|是何人|是什么人|是什么身份|是个什么人|是何许人也)'
    rf'|(?:谁是|(?:请)?介绍(?:一下)?)(?P<object>{NAME}))'
)
# Older editions use 覆姓 as well as 复姓, and often omit commas between the names.
REGISTER = re.compile(
    rf'(?:覆姓|复姓|姓)(?P<surname>{HAN}{{1,2}}?)[，,、]?名(?:叫|曰)?'
    rf'(?P<given>{HAN}{{1,3}}?)[，,、]?(?:表)?字(?P<style>{HAN}{{1,3}})(?=[，,。；！？”\s]|$)'
    rf'(?:[，,]后改(?:字|为)?(?P<later>{HAN}{{1,3}})(?=[，,。；！？”\s]|$))?'
)
SENTENCE = re.compile(r'[^。！？；\n]+[。！？；]?')
APPOSITION = r'(?:侄孙女|侄孙|侄女|侄儿|外甥女|外甥|孙女|之子|之女|长子|次子|幼子|女儿|妹妹|兄长|丫鬟|丫环|丫头|侍女|乳母|奶娘)'
ROLE = r'(?:丫鬟|丫头|婢女|婢|侍女|奶娘|乳母|女儿|儿子|夫人|妻子|侄女|妹妹|之子|之女|先生|管家)'
FAMILIAR = re.compile(rf'({HAN})(姐|哥)(?:儿)?')
NAMED = r'(?:学名|本名|乳名|原名|小名|名唤|名叫|名曰)(?:叫做|为|叫|唤)?'


def _title_alias(engine, surface):
    """Corroborate a familiar name with independent chapter title/opening pairs."""
    match = FAMILIAR.fullmatch(surface)
    if not match or match[1] in '大二三四五六七八九十兄姊姐哥':
        return None, []
    stem = match[1] + match[2]
    opening = re.compile(r'(?:话说|且说|却说|且言)' + re.escape(stem) + r'儿?(?![妹兄弟夫])')
    candidates = {n for n in engine.resolver.names if len(n) == 3 and
                  n[0] in SURNAMES and n.endswith(match[1])}
    witnesses = defaultdict(list)
    for chunk in engine.chunks:
        if chunk.start or not opening.match(chunk.text):
            continue
        for n in candidates:
            if any(part.startswith(n) for part in chunk.chapter_title.split()):
                witnesses[n].append(dict(chapter=chunk.chapter, title=chunk.chapter_title,
                                         opening=chunk.text[:20], chunkId=chunk.id))
    # Even a single chapter pointing to a different person invalidates the mapping.
    if len(witnesses) != 1:
        return None, []
    name, sources = next(iter(witnesses.items()))
    if len({s['chapter'] for s in sources}) < 2:
        return None, []
    introduction = re.compile(NAMED + re.escape(name))
    if not any(introduction.search(c.text) for c in engine.chunks):
        return None, []
    return name, sources[:2]


def _register(engine):
    """Unambiguous full/courtesy-name pairs collected from explicit introductions."""
    if not hasattr(engine, '_identity_register'):
        pairs = defaultdict(set)
        for chunk in engine.chunks:
            for m in REGISTER.finditer(chunk.text):
                name = m['surname'] + m['given']
                pairs[name].add(name)
                pairs[m['style']].add(name)
                if m['later']:
                    pairs[m['later']].add(name)
        engine._identity_register = pairs
    return engine._identity_register


def _forms(engine, surface):
    registers = _register(engine).get(surface, ())
    if len(registers) == 1:
        canonical = next(iter(registers))
    elif registers or surface not in engine.resolver.names:
        return None, ()
    else:
        canonical, basis = engine.resolver.resolve(surface)
        if '歧义未决' in basis:
            return None, ()
    # Only accept a shortened name if the existing resolver maps it back to this person.
    forms = {canonical, surface}
    if len(canonical) == 3 and engine.resolver.resolve(canonical[1:])[0] == canonical:
        forms.add(canonical[1:])
    return canonical, forms


def _namesake_spans(engine):
    """Locate quoted introductions that listeners explicitly identify as namesakes."""
    if not hasattr(engine, '_identity_namesakes'):
        spans = defaultdict(set)
        story = re.compile(r'(?:这书上|故事中|书中)(?:乃是说|说的是|说|有)[^”\n]{1,195}”')
        namesake = re.compile(r'重名重姓|同名同姓|同名异人|重了我们|与.{1,8}同名')
        for chunk in engine.chunks:
            for scene in story.finditer(chunk.text):
                if namesake.search(chunk.text[scene.end():scene.end() + 140]):
                    spans[chunk.chapter].add((chunk.start + scene.start(), chunk.start + scene.end()))
        engine._identity_namesakes = spans
    return engine._identity_namesakes


def identity_hits(engine, question):
    """Return strongest first. Every quote is an exact substring of its own chunk."""
    match = PROMPT.fullmatch(re.sub(r'\s+', '', question).strip('？?。！!'))
    if not match or engine is None or not getattr(engine, 'resolver', None):
        return {}
    surface = match['subject'] or match['object']
    cache = getattr(engine, '_identity_hits', None)
    if cache is None:
        cache = engine._identity_hits = OrderedDict()
    if surface in cache:
        cache.move_to_end(surface)
        return cache[surface]
    titled_name, witnesses = _title_alias(engine, surface)
    if titled_name:
        name, forms = _forms(engine, titled_name)
    else:
        name, forms = _forms(engine, surface)
    found = []
    if name:
        target = '(?:' + '|'.join(re.escape(f) for f in sorted(forms, key=lambda s: (-len(s), s))) + ')'
        # Reported honorific followed immediately by the matching person's arrival.
        # Limit the allowed entourage to common nouns, never another named subject.
        arrival = re.compile(
            rf'[“‘]{re.escape(name[0])}(?:大|二|三)?(?:姑娘|小姐|公子|爷|夫人|太太|将军)来了[。！][”’]'
            rf'(?:一时|不一时|随后|须臾|少时)?[，,]?(?:果见|果然只见|只见|便见){re.escape(name)}'
            rf'(?:(?:带领|带着|领着)(?:众多|许多|几个|两个|众)?(?:丫环|丫鬟|丫头|媳妇|家人|随从){{1,2}})?'
            rf'(?:走进|进|走了进|进了)(?:院|门|屋|房)?来[。！]'
        ) if name[0] in SURNAMES else None
        # Each pattern binds the questioned person to the role or naming construction.
        # Mere co-occurrence with a relative, another person's name, or dialogue is insufficient.
        patterns = [
            (90, re.compile(target + rf'(?:原|本|亦|就|乃)?[是系乃](?:{HAN}{{1,8}}[之的])?' + ROLE)),
            (86, re.compile(r'(?:乳名|学名|本名|小名)(?:叫做|叫|唤|为)?' + target)),
            (80, re.compile(APPOSITION + target)),
            (76, re.compile(r'(?:更名|改名)(?:为|叫)?' + target)),
            (73, re.compile(r'(?:名唤|名叫|名曰|名为|取名)' + target)),
        ]
        for chunk in engine.chunks:
            if arrival:
                for m in arrival.finditer(chunk.text):
                    found.append((79, chunk.chapter, chunk.start + m.start(), len(m.group()),
                                  chunk.id, m.group()))
            for sentence in SENTENCE.finditer(chunk.text):
                raw = sentence.group()
                quote = raw.strip().lstrip('”’')
                if not quote:
                    continue
                registered = next((m for m in REGISTER.finditer(quote)
                                   if m['surname'] + m['given'] == name), None)
                if registered:
                    score, start, end = 100, registered.start(), registered.end()
                else:
                    if not any(f in quote for f in forms):
                        continue
                    evidence = next(((s, m) for s, pattern in patterns if (m := pattern.search(quote))), None)
                    if not evidence:
                        continue
                    score, m = evidence
                    start, end = m.span()
                # Retain local context and limit lengthy speeches. Never stitch across gaps.
                left = max(0, start - 72)
                dialogue = quote.rfind('：', left, start)
                if dialogue >= 0:
                    left = dialogue + 1
                excerpt = quote[left:end + 65].lstrip('“')
                absolute = chunk.start + sentence.start() + raw.index(quote) + start
                found.append((score, chunk.chapter, absolute,
                              len(excerpt), chunk.id, excerpt))
    ordered = {}
    seen = set()
    # An introduction repeated by chunk overlap counts once, using the fuller local context.
    namesakes = _namesake_spans(engine) if found else {}
    for _, chap, pos, _, cid, quote in sorted(found, key=lambda row: (-row[0], row[1], row[2], -row[3])):
        if any(start <= pos < end for start, end in namesakes.get(chap, ())):
            continue
        if (chap, pos) in seen or cid in ordered:
            continue
        ordered[cid] = {'name': name, 'quote': quote}
        if witnesses:
            ordered[cid]['aliasEvidence'] = witnesses
        seen.add((chap, pos))
        if len(ordered) == 5:
            break
    cache[surface] = ordered
    if len(cache) > 96:
        cache.popitem(last=False)
    return ordered
