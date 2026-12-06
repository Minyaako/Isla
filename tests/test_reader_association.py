import unittest
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import numpy as np
from collections import defaultdict

from memosearch.reader_association import recall


class CrossQuestionTests(unittest.TestCase):
    def setUp(self):
        ids = ['seed', 'other', 'decoy', 'same', 'a', 'b', 'c', 'd', 'e', 'f']
        self.chunks = {c: SimpleNamespace(text=c, chapter=1 if c in ('same','seed') else 2) for c in ids}
        self.engine = SimpleNamespace(by_id=self.chunks, chunks=list(self.chunks.values()),
                                      embedding_vectors=np.ones((len(ids), 2)))
        graph = nx.Graph()
        graph.add_edges_from([('c:'+c, 'e:赵云') for c in ('seed','other','same')])
        graph.add_edge('c:decoy','e:赵统')
        self.routes = SimpleNamespace(graph=graph, chunk={c:i for i,c in enumerate(ids)},
                                      query_entity_seeds=lambda q: ['e:赵云'] if '赵云' in q else [])
        self.rows = [dict(seq=1, query='赵云几岁', kind='passage', target='seed')]
        vector = patch('memosearch.reader_association.emb.query_vector', return_value=np.ones(2))
        score = patch('memosearch.reader_association.reranker.score', side_effect=lambda q,ps:
                      [5 if p in ('other','decoy','same') else 0 for p in ps])
        for p in (vector, score):
            p.start()
            self.addCleanup(p.stop)

    def call(self, q='赵云的儿子叫什么', previous='赵云几岁', blocked=()):
        chosen = list('abcdef')
        return recall(self.rows, previous, q, None, lambda q,c,r:(0.8,q==r['query']),
                      self.engine,self.routes,chosen,chosen,[q],set(),set(blocked))

    def test_only_attested_unendorsed_other_chapter_passage_is_eligible(self):
        result = self.call()
        self.assertEqual((result['source'],result['person'],result['target'],result['replaced']),
                         ('seed','赵云','other','f'))
        self.assertIsNone(self.call(blocked=['other']))
        self.assertIsNone(self.call('赵云几岁'))
        self.assertIsNone(self.call('另一人物的家世'))
        self.rows.append(dict(seq=2, query='赵云几岁', kind='reject', target='seed'))
        self.assertIsNone(self.call())

    def test_pronoun_requires_current_unambiguous_topic(self):
        self.assertEqual(self.call('他后来怎样')['facet'],'赵云后来怎样')
        self.assertIsNone(self.call('他后来怎样',previous='别的话题'))
        self.routes.graph.add_edge('c:seed','e:赵统')
        self.routes.query_entity_seeds=lambda q:['e:赵云','e:赵统']
        self.assertIsNone(self.call('他后来怎样'))

    def test_weak_textual_support_does_not_displace_tail(self):
        with patch('memosearch.reader_association.reranker.score', side_effect=lambda q,ps:[0.]*len(ps)):
            self.assertIsNone(self.call())

    def test_same_chapter_name_requires_new_text_and_direct_subject(self):
        self.engine._reader_naming_records = (
            defaultdict(dict,{'赵云':{'same':'姓赵，名云，字子龙'}}),defaultdict(set))
        path=self.call('他的字是什么？')
        self.assertEqual((path['target'],path['namingQuote']),('same','姓赵，名云，字子龙'))
        self.assertIsNone(self.call('他的字是什么？',blocked=['same']))
        self.assertFalse((self.call('他父亲的字是什么？') or {}).get('namingQuote'))
        self.chunks['seed'].text += '姓赵，名云，字子龙'
        self.assertIsNone(self.call('他的字是什么？'))
