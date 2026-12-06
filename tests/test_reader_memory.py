import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from memosearch.corpus import Chunk
from memosearch.reader_memory import ReaderMemory, _baseline


class ReaderFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.path = Path(self.scratch.name) / 'memory.db'
        self.service = ReaderMemory(self.path)
        self.reader = str(uuid4())
        self.chunks = {str(i): Chunk(str(i), 1 if i < 40 else 2, '原文', 0, 2, '证据') for i in range(45)}
        self.pool = list(self.chunks)[:40]
        book = patch('memosearch.reader_memory._book', side_effect=lambda n: ('正文', n, self.chunks))
        base = patch('memosearch.reader_memory._search_baseline', side_effect=self.baseline)
        score = patch('memosearch.reader_memory.reranker.score', side_effect=lambda q, ps: [0.1] * len(ps))
        runtime = patch('memosearch.reader_memory._runtime', return_value=(None, None, None))
        graph = patch('memosearch.reader_memory.query_subgraph', return_value=dict(nodes=[], edges=[], pathways=[]))
        for mock in (book, base, score, runtime, graph):
            mock.start()
            self.addCleanup(mock.stop)

    def baseline(self, name, query, progress=None):
        pool = list(self.pool)
        if query == '起点失活':
            pool = list(self.pool[1:]) + ['40']
        cue = np.array([0, 1] if query == '无关' else [1, 0], dtype=np.float32)
        return pool, pool[:2], pool[:6], [query], np.linspace(1, 0, 40)[None, :], cue, []

    def call(self, action, **fields):
        return self.service.dispatch(action, {'reader': self.reader, 'book': 'sanguo', **fields})

    def test_activation_ablation_context_and_undo_survive_restart(self):
        seed = self.call('search', query='初问')
        event = dict(kind='link', source='0', target='43', searchId=seed['searchId'])
        saved = self.call('feedback', **event)
        fid = saved['feedbackId']
        self.assertEqual(saved['query'], '初问')
        self.assertEqual(saved['change'], dict(kind='link', source='0', target='43', query='初问',
                                               beforeWeight=0, afterWeight=1))
        again = self.call('feedback', **event)
        self.assertEqual(again['feedbackId'], fid)
        self.assertEqual(again['change']['beforeWeight'], again['change']['afterWeight'])
        self.service = ReaderMemory(self.path)
        learned = self.call('search', query='换一种问法')
        self.assertEqual(learned['links'], [dict(source='0', target='43', weight=1.0)])
        self.assertEqual(learned['added'], ['43'])
        self.assertEqual(len(set(learned['pool'])), 40)
        selected = [r['id'] for r in learned['results']]
        self.assertEqual(len(set(selected)), 6)
        self.assertEqual(selected[:2], ['0', '1'])
        self.assertIn('43', selected)
        impact, = learned['impacts']
        self.assertEqual((impact['source'], impact['target'], impact['weight']), ('0', '43', 1))
        self.assertEqual((impact['beforeCandidate'], impact['afterCandidate']), (False, True))
        self.assertEqual((impact['beforeRank'], impact['afterRank']), (None, selected.index('43') + 1))
        for fields in (dict(mode='passage'), dict(mode='frozen'), dict(book='hongloumeng'),
                       dict(reader=str(uuid4())), dict(query='无关'), dict(query='起点失活')):
            with self.subTest(fields=fields):
                result = self.call('search', **{'query': '初问', **fields})
                self.assertNotIn('43', result['pool'])
                self.assertEqual(result['links'], [])
        for before in (1, 0):
            undone = self.call('undo', feedbackId=fid)
            self.assertFalse(undone['active'])
            self.assertEqual(undone['change'], {**saved['change'], 'beforeWeight':before, 'afterWeight':0})
        self.assertEqual(self.call('search', query='初问')['added'], [])
        with self.assertRaisesRegex(ValueError, '请重新检索'):
            self.call('feedback', **event)  # late duplicate cannot undo a retraction
        fresh = self.call('search', query='初问')
        again = self.call('feedback', **{**event, 'searchId': fresh['searchId']})
        self.assertTrue(again['active'])
        self.assertNotEqual(again['feedbackId'], fid)

    def test_observations_accumulate_and_cannot_be_forged_across_searches(self):
        first = self.call('search', query='问题一')
        args = dict(kind='link', source='0', target='43', searchId=first['searchId'])
        for fields in (dict(reader=str(uuid4())), dict(book='hongloumeng'), dict(source='7'),
                       dict(target='55'), dict(target='0'), dict(kind='passage')):
            with self.assertRaises(ValueError):
                self.call('feedback', **{**args, **fields})
        fid = self.call('feedback', **args)['feedbackId']
        with self.assertRaises(ValueError):
            self.call('undo', feedbackId=fid, reader=str(uuid4()))
        second = self.call('search', query='问题二')
        self.call('feedback', **{**args, 'searchId': second['searchId']})
        self.assertEqual(self.call('search', query='问题三')['links'][0]['weight'], 2.0)

    def test_passage_feedback_and_manual_chapter_lookup(self):
        sid = self.call('search', query='问题')['searchId']
        self.call('feedback', searchId=sid, kind='passage', source='5', target='5')
        before = self.call('search', mode='frozen', query='问题')
        after = self.call('search', mode='passage', query='问题')
        self.assertEqual(before['pool'], after['pool'])
        self.assertEqual(after['results'][0]['id'], '5')
        self.assertEqual(after['links'], [])
        self.assertEqual(len(self.call('lookup', chapter=2, keyword='证')['results']), 5)
        self.assertEqual(self.call('lookup', chapter=2, keyword='无')['results'], [])
        with self.assertRaises(ValueError):
            self.call('lookup', chapter=True)

    def test_undo_reports_original_query_context_and_saturated_weights(self):
        def submit(query, **scope):
            seed = self.call('search', query=query, **scope)
            return self.call('feedback', kind='passage', source='0', target='0',
                             searchId=seed['searchId'], **scope)

        observations = [submit(f'提问{i}') for i in range(4)]
        extra = observations[-1]['change']
        self.assertEqual((extra['beforeWeight'], extra['afterWeight']), (3, 3))
        submit('提问0', reader=str(uuid4()))
        submit('提问0', book='hongloumeng')
        unrelated = submit('无关')
        self.service = ReaderMemory(self.path)
        for idx, (before, after) in enumerate(((3, 3), (3, 2), (2, 1), (1, 0))):
            req = dict(feedbackId=observations[idx]['feedbackId'], query='无关')
            change = self.call('undo', **req)['change']
            self.assertEqual(change, dict(kind='passage', source='0', target='0', query=f'提问{idx}',
                                          beforeWeight=before, afterWeight=after))
            duplicate = self.call('undo', **req)['change']
            self.assertEqual((duplicate['beforeWeight'], duplicate['afterWeight']), (after, after))
        other = self.call('undo', feedbackId=unrelated['feedbackId'])['change']
        self.assertEqual((other['query'], other['beforeWeight'], other['afterWeight']), ('无关', 1, 0))

    def test_passage_only_scores_in_pool_link_target_without_traversing(self):
        old = self.call('search', query='初问')
        self.call('feedback', searchId=old['searchId'], kind='link', source='0', target='9')
        run = self.call('search', query='初问', mode='passage')
        impact, = run['impacts']
        self.assertEqual((impact['kind'], impact['mechanism'], impact['source'], impact['target']),
                         ('link', 'targetScore', '0', '9'))
        self.assertFalse(impact['exactEndorsement'])
        self.assertEqual(run['pool'], old['pool'])
        self.assertEqual(run['links'], [])

    def test_exact_endorsement_crosses_anchors_and_is_reversible(self):
        query = '曹操爹是谁'
        old = self.call('search', query=query)
        for position in (1, 2):
            with self.subTest(position=position):
                cid = old['baseResults'][position]
                action = self.call('feedback', searchId=old['searchId'], kind='passage', source=cid, target=cid)
                new = self.call('search', query=query + '？')
                impact, = new['impacts']
                self.assertEqual((impact['beforeRank'], impact['afterRank']), (position+1, 1))
                self.assertTrue(impact['exactEndorsement'])
                self.assertEqual(new['results'][0]['id'], cid)
                self.assertEqual(set(new['baseResults']), {c['id'] for c in new['results']})
                self.assertEqual(new['links'], [])
                self.assertEqual(self.call('search', query=query, mode='frozen')['results'], old['results'])
                paraphrase = self.call('search', query='另一种问法')
                self.assertFalse(paraphrase['impacts'][0]['exactEndorsement'])
                self.assertNotEqual(paraphrase['results'][0]['id'], cid)
                self.assertEqual(self.call('search', query='无关')['impacts'], [])
                self.call('undo', feedbackId=action['feedbackId'])
                restored = self.call('search', query=query)
                self.assertEqual(restored['results'], old['results'])
                self.assertEqual(restored['impacts'], [])

    def test_reject_replaces_anchor_then_undo_recovers_prior_opinion(self):
        question = '曹操爹是谁'
        original = self.call('search', query=question)
        args = dict(searchId=original['searchId'], source='0', target='0')
        req = str(uuid4())
        positive = self.call('feedback', **args, kind='passage', requestId=req)
        negative = self.call('feedback', **args, kind='reject')
        self.assertEqual(negative['decision'], dict(before='passage', after='reject'))
        self.assertEqual((negative['change']['beforeWeight'], negative['change']['afterWeight']), (1, -1))
        replay = self.call('feedback', **args, kind='passage', requestId=req)
        self.assertEqual(replay['feedbackId'], positive['feedbackId'])
        self.assertTrue(replay['replayed'])
        self.assertEqual(replay['decision'], dict(before='reject', after='reject'))
        with self.assertRaisesRegex(ValueError, '操作标识'):
            self.call('feedback', **args, kind='reject', requestId=req)
        duplicate = self.call('feedback', **args, kind='reject')
        self.assertEqual(duplicate['feedbackId'], negative['feedbackId'])
        self.assertEqual(duplicate['change']['beforeWeight'], -1)
        result = self.call('search', query=question+'？')
        impact, = result['impacts']
        self.assertEqual((impact['kind'], impact['weight'], impact['beforeRank'], impact['afterRank']),
                         ('reject', -1., 1, None))
        self.assertTrue(impact['exactRejection'])
        self.assertTrue(impact['afterCandidate'])
        self.assertEqual(result['pool'], original['pool'])
        self.assertEqual([c['id'] for c in result['results']], ['1','2','3','4','5','6'])
        for scope in (dict(mode='frozen'), dict(reader=str(uuid4())), dict(book='hongloumeng')):
            self.assertEqual(self.call('search', query=question, **scope)['results'], original['results'])
        related = self.call('search', query='相近问题')
        self.assertFalse(related['impacts'][0]['exactRejection'])
        self.assertEqual(related['results'][0]['id'], '0')
        self.assertEqual(self.call('search', query='无关')['impacts'], [])
        again = self.call('feedback', **args, kind='passage')
        self.assertNotEqual(again['feedbackId'], positive['feedbackId'])
        self.assertEqual(again['change']['afterWeight'], 1)
        for fid, restored in [(again['feedbackId'],'reject'), (negative['feedbackId'],'passage'),
                              (positive['feedbackId'], None)]:
            self.assertEqual(self.call('undo', feedbackId=fid)['decision']['after'], restored)
        self.assertEqual(self.call('search', query=question)['results'], original['results'])
        self.assertTrue(self.call('feedback', **args, kind='reject')['active'])

    def test_latest_same_question_overrides_net_and_does_not_reduce_link_weight(self):
        earlier = self.call('search', query='同一问')
        later = self.call('search', query='同一问')
        self.call('feedback', searchId=earlier['searchId'], kind='passage', source='2', target='2')
        self.call('feedback', searchId=earlier['searchId'], kind='link', source='1', target='2')
        negative = self.call('feedback', searchId=later['searchId'], kind='reject', source='2', target='2')
        self.assertEqual(negative['change']['afterWeight'], 0)
        result = self.call('search', query='同一问')
        self.assertEqual(result['links'], [dict(source='1',target='2',weight=1.)])
        self.assertNotIn('2', [r['id'] for r in result['results']])
        impact = next(i for i in result['impacts'] if i['kind']=='reject')
        self.assertEqual((impact['weight'],impact['exactRejection']), (0., True))
        self.call('undo', feedbackId=negative['feedbackId'])
        self.assertEqual(self.call('search', query='同一问')['results'][0]['id'], '2')

    def test_negative_weight_cap_and_six_results_when_only_five_unblocked(self):
        seed_results = [self.call('search', query='原问') for _ in range(4)]
        for seed in seed_results:
            negative = self.call('feedback', searchId=seed['searchId'], kind='reject', source='3', target='3')
        self.assertEqual((negative['change']['beforeWeight'], negative['change']['afterWeight']), (-3., -3.))
        self.assertEqual(self.call('undo', feedbackId=negative['feedbackId'])['change']['afterWeight'], -3.)
        self.pool = self.pool[:6]
        with patch('memosearch.reader_memory._search_baseline', return_value=(
                self.pool, self.pool[:2], self.pool, ['原问'], np.zeros((1,6)), np.array([1.,0.]), [])):
            result = self.call('search', query='原问')
        self.assertEqual([c['id'] for c in result['results']], ['0','1','2','4','5','3'])
        self.assertEqual(result['impacts'][0]['afterRank'], 6)

    def test_import_legacy_evidence_and_reverse_it(self):
        path = Path(self.scratch.name)/'legacy.db'
        old, sid = str(uuid4()), str(uuid4())
        db = sqlite3.connect(path)
        with db:
            db.executescript("""
                CREATE TABLE reader_search(id TEXT PRIMARY KEY, reader TEXT, corpus TEXT,
                    query TEXT, vector BLOB, shown TEXT);
                CREATE TABLE reader_feedback(id TEXT PRIMARY KEY, search_id TEXT, kind TEXT,
                    source TEXT, target TEXT, active INTEGER DEFAULT 1,
                    UNIQUE(search_id,kind,source,target));""")
            db.execute('INSERT INTO reader_search VALUES (?,?,?,?,?,?)',
                       (sid,self.reader,'sanguo','旧题',np.array([1,0],dtype=np.float32).tobytes(),json.dumps(['3'])))
            db.execute('INSERT INTO reader_feedback VALUES (?,?,?,?,?,?)', (old,sid,'passage','3','3',1))
        db.close()
        self.service = ReaderMemory(path)
        rejected = self.call('feedback', searchId=sid, kind='reject', source='3', target='3')
        self.assertEqual(rejected['change']['beforeWeight'], 1)
        self.service = ReaderMemory(path)
        self.assertEqual(self.call('undo', feedbackId=rejected['feedbackId'])['decision']['after'], 'passage')
        self.assertEqual(self.call('undo', feedbackId=old)['change']['afterWeight'], 0)


class AnchorTests(unittest.TestCase):
    def test_single_question_missing_dense_anchor_keeps_all_budgets(self):
        pool = [str(i) for i in range(40)]
        nodes = {c: SimpleNamespace(text=c) for c in pool + ['anchor']}
        def fake_retrieve(question, facets, routes, engine, index, *, observe):
            observe(question, np.array([1.]), dict(seeds=[], origins=[], paths={}))
            return pool.copy(), ['0', 'anchor'], None
        with patch('memosearch.reader_memory._runtime', return_value=(SimpleNamespace(by_id=nodes), None, None)), \
             patch('memosearch.reader_memory.retrieve', side_effect=fake_retrieve), \
             patch('memosearch.reader_memory.reranker.score', return_value=tuple(range(40))), \
             patch('memosearch.reader_memory.emb.query_vector', return_value=np.array([1.])):
            current, anchors, selected, *_ = _baseline.__wrapped__('sanguo', '谁？')
        self.assertEqual(len(set(current)), 40)
        self.assertEqual(len(set(selected)), 6)
        self.assertTrue(set(selected) <= set(current))
        self.assertEqual(selected[:2], anchors)


if __name__ == '__main__':
    unittest.main()
