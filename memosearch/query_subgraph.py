"""Render recorded episode expansions and their attested local graph context."""

NODE_LIMIT = 22
EDGE_LIMIT = 36


def query_subgraph(routes, traces, pool, chosen, *, show_seeds=False):
    graph = routes.graph
    ranks = {'c:' + c: i for i, c in enumerate(chosen, 1)}
    pool_rank = {c: i for i, c in enumerate(pool)}
    seed_ids = {node for _, record in traces for node in record['seeds']}
    origin_ids = {node for _, record in traces for node in record['origins']}
    nodes, edges, pathways = {}, {}, []

    def add(node):
        if node in nodes:
            return True
        if node not in graph or len(nodes) >= NODE_LIMIT:
            return False
        meta = graph.nodes[node]
        item = dict(id=node, type=meta['type'], label=meta['title'], seed=node in seed_ids)
        if item['type'] == 'chunk':
            chunk = routes.engine.by_id[meta['chunk_id']]
            item.update(label=f'第{chunk.chapter}回 · 片段{int(chunk.id.split("_")[-1])+1}',
                        chapter=chunk.chapter, chunkId=chunk.id, excerpt=chunk.text[:150],
                        start=chunk.start, end=chunk.end)
            if node in ranks:
                item['rank'] = ranks[node]
        elif item['type'] == 'event':
            ev = meta['detail']
            citations = [n[2:] for n in graph[node] if n.startswith('c:')]
            citation = min(citations, key=lambda c: (ranks.get('c:' + c, 99), c))
            item.update(chapter=ev['chapter'], chunkId=citation, excerpt=ev['text'],
                        start=ev['start'], end=ev['end'], origin=node in origin_ids)
        nodes[node] = item
        return True

    def edge(a, b, kind, label):
        key = (a, b, kind)
        if key not in edges and len(edges) < EDGE_LIMIT:
            edges[key] = dict(source=a, target=b, type=kind, label=label)

    for node in ranks:
        add(node)
    if show_seeds:
        for node in sorted(seed_ids, key=lambda n: (not n.startswith('e:'), n))[:8]:
            add(node)
    # Rank real expansion records by proximity to returned evidence. The displayed
    # order is for presentation only; it is not an observed random-walk sequence.
    options = []
    for text, record in traces:
        for cid, (src, dst, people) in record['paths'].items():
            if cid not in pool_rank or src not in record['origins'] or not people:
                continue
            source = routes.mem.by_id[src]
            source_cid = min(source['chunks'], key=lambda c: (ranks.get('c:'+c, 99), pool_rank.get(c, 99), c))
            priority = (ranks.get('c:'+cid, 99), ranks.get('c:'+source_cid, 99), pool_rank[cid])
            options.append((priority, text, src, dst, source_cid, cid, people))
    used_targets = set()
    for _, text, src, dst, source_cid, cid, people in sorted(options, key=lambda x: x[0]):
        if dst in used_targets:
            continue
        source_chunk, target_chunk = 'c:' + source_cid, 'c:' + cid
        shared = ['e:'+p for p in people if graph.has_edge(src, 'e:'+p) and graph.has_edge(dst, 'e:'+p)]
        shared.sort(key=lambda p: (p not in seed_ids, p not in nodes, p))
        if not shared or not graph.has_edge(src, source_chunk) or not graph.has_edge(dst, target_chunk):
            continue
        group = [src, dst, source_chunk, target_chunk, shared[0]]
        if len(set(group) - nodes.keys()) + len(nodes) > NODE_LIMIT:
            continue
        for node in group:
            add(node)
        edge(src, dst, 'association', '跨回情景 · 共同人物')
        pathways.append(dict(query=text, source=src, target=dst, sourceChunk=source_cid,
                             targetChunk=cid, sharedPeople=shared[:1]))
        used_targets.add(dst)
        if len(pathways) == 2:
            break

    # Give each selected passage at least one real neighbor where possible.
    for cid in chosen:
        chunk_node = 'c:'+cid
        neighbors = sorted(graph[chunk_node], key=lambda n: (
            n not in nodes, n not in seed_ids, n not in origin_ids, n.startswith('v:'), n))
        if neighbors:
            add(neighbors[0])
    # Fill remaining space with query entities and cited events attached to evidence.
    for kind in ('entity', 'event'):
        for cid in chosen:
            neighbors = [n for n in graph['c:'+cid] if graph.nodes[n]['type'] == kind and n not in nodes]
            neighbors.sort(key=lambda n: (n not in seed_ids, n not in origin_ids, n))
            if neighbors:
                add(neighbors[0])

    # Add citations and participant edges for displayed associations first. This
    # keeps the path auditable even if numerous weaker mention edges hit the cap.
    for path in pathways:
        for event, cid in [(path['source'], path['sourceChunk']), (path['target'], path['targetChunk'])]:
            edge(event, 'c:'+cid, 'evidence', '原文出处')
            person = path['sharedPeople'][0]
            edge(person, event, 'participant', graph[person][event]['relation'])
    for a, b, attrs in graph.subgraph(nodes).edges(data=True):
        kinds = {nodes[a]['type']: a, nodes[b]['type']: b}
        if 'chunk' in kinds and 'event' in kinds:
            edge(kinds['event'], kinds['chunk'], 'evidence', '原文出处')
        elif 'entity' in kinds and 'event' in kinds:
            edge(kinds['entity'], kinds['event'], 'participant', attrs['relation'])
        elif 'entity' in kinds and 'chunk' in kinds:
            edge(kinds['entity'], kinds['chunk'], 'mention', attrs['relation'])
    return dict(nodes=list(nodes.values()), edges=list(edges.values()), pathways=pathways)
