"""Scoped graph-to-episode retrieval. Every expansion retains its source event."""
from collections import defaultdict
import networkx as nx
import numpy as np
from scipy.sparse import diags
from .episodic import scoped_memory

class EpisodeRoutes:
    def __init__(self,engine,cap):
        self.engine=engine
        self.allowed=np.array(engine._allowed(cap))
        graph,self.resolver,_,_=engine.graph_scope(cap)
        self.graph=graph
        if engine.annotations is None: raise ValueError('需要自动事件标注')
        self.mem=scoped_memory(engine,cap)
        nodes=list(graph);self.node={n:i for i,n in enumerate(nodes)}
        mat=nx.to_scipy_sparse_array(graph,nodelist=nodes,weight='weight',format='csr')
        degree=np.asarray(mat.sum(axis=1)).ravel()
        self.walk=(diags(1/np.maximum(degree,1e-15))@mat).T.tocsr()
        self.dangling=degree==0
        self.chunk={engine.chunks[i].id:i for i in self.allowed}
        self.at=defaultdict(list)
        for ev in self.mem.episodes:
            for c in ev['chunks']:self.at[self.chunk[c]].append(ev)
    def query_entity_seeds(self, question):
        return ['e:'+name for name in self.resolver.query_entities(question) if 'e:'+name in self.node]

    def search(self,q,vec,graph_on,episode_on,*,on_seeds=None,entity_seeds=None):
        e=self.engine; sims=e.embedding_vectors@vec
        order=sorted(self.allowed,key=lambda i:(-sims[i],i));direct={i:k for k,i in enumerate(order,1)}
        seed=np.zeros(len(self.node))
        for i in order[:5]:seed[self.node['c:'+e.chunks[i].id]]+=1
        if entity_seeds is None:
            entity_seeds=self.query_entity_seeds(q)
        for node in entity_seeds:seed[self.node[node]]+=1
        seed/=seed.sum()
        seeds=['c:'+e.chunks[i].id for i in order[:5]]+entity_seeds
        if on_seeds is not None:
            on_seeds(seeds)
        def walk():
            x=seed.copy()
            for _ in range(80):
                y=.22*seed+.78*(self.walk@x+x[self.dangling].sum()*seed)
                if abs(y-x).sum()<1e-7:break
                x=y
            return y
        scores={i:1/(20+direct[i]) for i in order[:40]}
        trace={};origins=[]
        if graph_on:
            x=walk()
            def strength(ev):return x[self.node[ev['id']]]
            origins=sorted((ev for ev in self.mem.episodes if strength(ev)>0),key=strength,reverse=True)[:8]
            gr=sorted(self.allowed,key=lambda i:-x[self.node['c:'+e.chunks[i].id]])[:40]
            for k,i in enumerate(gr,1):scores[i]=scores.get(i,0)+.75/(20+k)
        elif episode_on:
            origins=list({ev['id']:ev for i in order[:5] for ev in self.at[i]}.values())[:8]
        if episode_on:
            paths={}
            for j,src in enumerate(origins):
                for k,link in enumerate(self.mem.related(src['id'],8)['links']):
                    for c in link['episode']['chunks']:
                        i=self.chunk[c];s=1/(1+j/8+k/8)
                        if i not in paths or s>paths[i][0]:paths[i]=(s,src['id'],link['target'],link['shared_people'])
            # Re-score the independently discovered neighbors against the query.
            ranked=sorted(paths,key=lambda i:-(sims[i]+.08*paths[i][0]))
            for k,i in enumerate(ranked,1):
                scores[i]=scores.get(i,0)+1/(20+k)
                trace[e.chunks[i].id]=paths[i][1:]
        pool=sorted(scores,key=lambda i:(-scores[i],direct[i]))[:40]
        top=order[:2]+[i for i in pool if i not in order[:2]][:4]
        return dict(candidate=[e.chunks[i].id for i in pool],top=[e.chunks[i].id for i in top],
                    paths=trace,origins=[s['id'] for s in origins],
                    seeds=seeds)
